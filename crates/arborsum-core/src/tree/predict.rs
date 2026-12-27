//! Exact single-row and zero-allocation cache-tiled parallel CPU tree inference.
//!
//! # Routing & Parity Guarantees
//! - **Numerical splits:** Finite values route left iff `fval <= threshold` in `f64`, matching
//!   [`NumericalBinMapper`](crate::binning::NumericalBinMapper) closed-right `(ub_{b-1}, ub_b]`
//!   bins identically across `-0.0`, `+0.0`, 1-ULP subnormals, and `±f64::MAX`. A threshold of
//!   `f64::INFINITY` routes all finite values left and `NaN` via `default_left`.
//! - **Missing values:** `NaN` unconditionally routes via [`TreeNode::default_left`] (never
//!   silently coerced to `0.0`).
//! - **Non-finite rejection:** `±inf` anywhere in a single row or batch matrix is rejected upfront
//!   with [`ArborError::InvalidFloat`] at the lexicographically earliest `(row, col)` regardless
//!   of thread count.
//! - **Bit-exact determinism (`0` ULP):** Every row accumulates
//!   `(((base_score + tree_0) + tree_1) + ... + tree_{T-1})` in strict sequential tree order,
//!   ensuring single-row, 1-thread batch, and N-thread batch inference are bit-for-bit identical.

#![deny(unsafe_code)]

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, __m256, __m256d, __m256i, _CMP_GT_OQ, _CMP_NLE_UQ, _CMP_UNORD_Q, _mm256_add_epi32,
    _mm256_add_pd, _mm256_and_ps, _mm256_and_si256, _mm256_blendv_ps, _mm256_castps_si256,
    _mm256_castsi256_ps, _mm256_castsi256_si128, _mm256_cmp_ps, _mm256_extracti128_si256,
    _mm256_i32gather_epi32, _mm256_i32gather_pd, _mm256_i32gather_ps, _mm256_load_ps,
    _mm256_load_si256, _mm256_loadu_pd, _mm256_loadu_ps, _mm256_movemask_ps, _mm256_or_ps,
    _mm256_permute2x128_si256, _mm256_permutevar8x32_epi32, _mm256_permutevar8x32_ps,
    _mm256_set1_epi32, _mm256_set1_ps, _mm256_setr_epi32, _mm256_setzero_ps, _mm256_setzero_si256,
    _mm256_slli_epi32, _mm256_storeu_pd, _mm256_storeu_si256, _mm256_sub_epi32,
    _mm256_unpackhi_epi32, _mm256_unpackhi_epi64, _mm256_unpacklo_epi32, _mm256_unpacklo_epi64,
};
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ops::Range;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::binning::canonicalize_f64;
use crate::dataset::{
    ColMajorView, CsrView, FloatElement, RowBlockView, RowMajorView, validate_col_major_no_inf,
    validate_csr_no_inf, validate_row_block_no_inf, validate_row_major_no_inf,
    validate_slice_no_inf,
};
use crate::error::{ArborError, Result};
#[cfg(target_arch = "x86_64")]
use crate::kernels::is_avx512_available;
use crate::kernels::sigmoid_f64;
use crate::parallel::ThreadPool;
use crate::tree::ir::{
    EnsembleTrees, FlatTree, LGB_ZERO_AS_MISSING_THRESHOLD, MAX_OBLIVIOUS_DEPTH, NODE_FLAG_IS_LEAF,
    ObliviousSplit, ObliviousTree, PostTransform, TreeEnsemble, TreeNode,
};
#[cfg(target_arch = "x86_64")]
use crate::tree::predict_avx512;

/// Runtime SIMD dispatch backend for CPU tree inference, resolved once at batch entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PredictSimdMode {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

#[cfg(test)]
std::thread_local! {
    static TEST_SIMD_OVERRIDE: core::cell::Cell<Option<PredictSimdMode>> =
        const { core::cell::Cell::new(None) };
}

impl PredictSimdMode {
    #[inline]
    pub(super) fn detect() -> Self {
        #[cfg(test)]
        if let Some(forced) = TEST_SIMD_OVERRIDE.with(core::cell::Cell::get) {
            return forced;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if is_avx512_available() {
                return Self::Avx512;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return Self::Avx2;
            }
        }
        Self::Scalar
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    const fn has_avx512(self) -> bool {
        matches!(self, Self::Avx512)
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    const fn has_avx2(self) -> bool {
        matches!(self, Self::Avx2 | Self::Avx512)
    }

    #[inline(always)]
    fn simd_f32_lanes_for_cols(self, is_rm_f32: bool, n_cols: usize) -> usize {
        if !is_rm_f32 {
            return 0;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if self.has_avx512() && n_cols <= predict_avx512::AVX512_MAX_GATHER_COLS {
                return 16;
            }
            if self.has_avx2() && n_cols <= (i32::MAX as usize) / 8 {
                return 8;
            }
        }
        let _ = n_cols;
        0
    }

    #[inline(always)]
    fn simd_f32_lanes<M: MatrixRows>(self, matrix: &M) -> usize {
        match matrix.row_major_f32() {
            Some((_, n_cols)) => self.simd_f32_lanes_for_cols(true, n_cols),
            None => 0,
        }
    }
}

#[cfg(test)]
pub(super) fn with_forced_simd_mode<R>(mode: PredictSimdMode, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<PredictSimdMode>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_SIMD_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let prev = TEST_SIMD_OVERRIDE.with(|cell| cell.replace(Some(mode)));
    let _guard = Reset(prev);
    f()
}

/// Row tile height for cache-tiled batch inference (`64` rows keep output accumulators and
/// active feature slices resident in L1d).
pub const INFER_ROW_TILE: usize = 64;

/// Tree tile width for cache-tiled batch inference (`32` trees keep traversed nodes hot in
/// L1d/L2 across all rows in the active row tile).
pub const INFER_TREE_TILE: usize = 32;

/// Maximum tree depth supported by the stack-resident complete-binary [`FlatArrayTree`].
pub(super) const ARRAY_TREE_MAX_DEPTH: usize = 6;

/// 1-indexed internal heap array length in [`FlatArrayTree`] (`2^6 = 64`; slot `0` is unused,
/// root is at index `1`, and internal nodes for depth `D` occupy `1..(1 << D)`).
pub(super) const ARRAY_TREE_INTERNAL_SLOTS: usize = 1usize << ARRAY_TREE_MAX_DEPTH;

/// Maximum terminal leaf value slots in [`FlatArrayTree`] (`2^6 = 64`).
pub(super) const ARRAY_TREE_MAX_LEAVES: usize = 1usize << ARRAY_TREE_MAX_DEPTH;

/// Total 1-indexed heap slots used when materializing [`FlatArrayTree`] (`64 + 64 = 128`).
pub(super) const ARRAY_TREE_MAX_HEAP_NODES: usize =
    ARRAY_TREE_INTERNAL_SLOTS + ARRAY_TREE_MAX_LEAVES;

/// Minimum active tile rows required before amortizing [`FlatArrayTree`] stack materialization
/// for shallow trees (`max_depth <= 3`). Deeper trees require larger tiles via
/// [`flat_tree_min_simd_tile_rows`] so stack materialization always amortizes cleanly over 8-row
/// ILP pointer chasing.
const ARRAY_TREE_MIN_TILE_ROWS: usize = 16;

/// Maximum threshold returned by [`flat_tree_min_simd_tile_rows`] (`2 * HYBRID_SUB_TILE = 128`
/// rows on native targets so Hybrid Top-6 materialization always amortizes across at least two
/// full 64-row compaction sub-tiles for large deep trees).
#[cfg(not(miri))]
const ARRAY_TREE_MAX_MIN_TILE_ROWS: usize = 128;
#[cfg(miri)]
const ARRAY_TREE_MAX_MIN_TILE_ROWS: usize = ARRAY_TREE_MIN_TILE_ROWS;

/// Returns the minimum tile row count at which [`FlatArrayTree`] / [`FlatArrayTreeF32`] /
/// Hybrid Top-6 materialization amortizes over 8-row lockstep pointer chasing for a tree of
/// depth `max_depth` and `num_leaves` leaves on a SIMD width of `simd_f32_lanes` (`16` for
/// AVX-512, `8` for AVX2, `0` for general `MatrixRows`).
///
/// Derived from first-principles build-vs-traverse cost: Top-`min(D, 6)` materialization visits
/// at most `min(num_leaves - 1, 63)` distinct internal nodes, so leaf-wise `d > 6` trees with
/// `<= 64` leaves (`<= 63` internal nodes) break even at `32` rows under `8..=16`-lane SIMD.
#[inline(always)]
pub(crate) const fn flat_tree_min_simd_tile_rows(
    max_depth: u32,
    num_leaves: u32,
    simd_f32_lanes: usize,
) -> usize {
    #[cfg(miri)]
    {
        let _ = (max_depth, num_leaves, simd_f32_lanes);
        ARRAY_TREE_MIN_TILE_ROWS
    }
    #[cfg(not(miri))]
    {
        if max_depth <= 3 || num_leaves <= 8 {
            16
        } else if max_depth == 4 || num_leaves <= 16 {
            if simd_f32_lanes >= 16 { 16 } else { 32 }
        } else if max_depth <= 6 || num_leaves <= 64 {
            // Covers d in 5..=6 AND leaf-wise d > 6 trees with <= 64 leaves
            // (<= 63 internal nodes total -> Top-6 build cost <= complete d=6 tree!).
            if simd_f32_lanes >= 8 {
                32
            } else if max_depth == 5 || num_leaves <= 32 {
                48
            } else {
                64
            }
        } else if num_leaves <= 128 || (simd_f32_lanes >= 16 && num_leaves <= 256) {
            // Single 64-row HybridSparseBuffers sub-tile amortizes 63 Top-6 slots.
            64
        } else {
            ARRAY_TREE_MAX_MIN_TILE_ROWS
        }
    }
}

/// Pure-numerical split comparison mode for pointer-chasing traversal.
pub(super) const NUM_CMP_LE: u8 = 0;
pub(super) const NUM_CMP_LT: u8 = 1;
pub(super) const NUM_CMP_MIXED: u8 = 2;

/// Specialized [`FlatArrayTree`] / Hybrid Top-6 routing mode combining comparison operator
/// (`<=`, `<`, or mixed per-node) and missing-value direction (`default_left` uniform vs mixed).
const ARRAY_MODE_LE_DEF_LEFT: u8 = 0;
const ARRAY_MODE_LE_MIXED_DEF: u8 = 1;
const ARRAY_MODE_LT_DEF_LEFT: u8 = 2;
const ARRAY_MODE_LT_MIXED_DEF: u8 = 3;
const ARRAY_MODE_MIXED: u8 = 4;

/// Returns the pure-numerical comparison mode for a validated fast-numerical [`FlatTree`].
#[inline(always)]
pub(super) const fn tree_num_cmp_mode(tree: &FlatTree) -> u8 {
    if !tree.has_strict_lt_splits() {
        NUM_CMP_LE
    } else if !tree.has_le_numerical_splits() {
        NUM_CMP_LT
    } else {
        NUM_CMP_MIXED
    }
}

/// Selects the specialized [`FlatArrayTree`] / Hybrid Top-6 mode from tree comparison mode and
/// whether any materialized top-level slot routes `NaN` right (`!default_left()`).
#[inline(always)]
const fn select_array_mode(cmp_mode: u8, any_default_right: bool) -> u8 {
    match (cmp_mode, any_default_right) {
        (NUM_CMP_LE, false) => ARRAY_MODE_LE_DEF_LEFT,
        (NUM_CMP_LE, true) => ARRAY_MODE_LE_MIXED_DEF,
        (NUM_CMP_LT, false) => ARRAY_MODE_LT_DEF_LEFT,
        (NUM_CMP_LT, true) => ARRAY_MODE_LT_MIXED_DEF,
        _ => ARRAY_MODE_MIXED,
    }
}

/// Sub-tile height for Hybrid Top-6 + Sparse Tail stack compaction (`64` rows keeps `tile_vals`,
/// `tail_rows`, and `tail_nodes` = `896` bytes hot in L1d with zero heap allocation).
pub(super) const HYBRID_SUB_TILE: usize = 64;

/// Minimum continuing depth-6 frontier slots (`>= 48` of `64`, i.e. `>= 75%`) at which direct
/// 8-row continuation evaluation outperforms 64-row sparse compaction buffer round-trips.
pub(super) const HYBRID_DENSE_FRONTIER_MIN_SLOTS: u32 = 48;

/// Compact row capacity for tiny micro-batches (`n_rows <= 16`) on narrow [`ColMajorView`]
/// matrices, avoiding large stack-buffer zeroing when [`FlatArrayTree`] is inactive.
const COL_MAJOR_MICRO_ROWS: usize = ARRAY_TREE_MIN_TILE_ROWS;

/// Base row tile height for stack-transposed [`ColMajorView`] inference (`64` on native; `16`
/// under Miri to keep interpreter frames compact while still exercising [`FlatArrayTree`]).
#[cfg(not(miri))]
const COL_MAJOR_TILE_ROWS: usize = INFER_ROW_TILE;
#[cfg(miri)]
const COL_MAJOR_TILE_ROWS: usize = 16;

/// Maximum row stripe height when transposing narrow [`ColMajorView`] matrices into the L2-sized
/// stack buffer (`512` on native so `<= 32`-feature matrices amortize 2D L1d tree batches across
/// `504..=512` rows; `32` under Miri).
#[cfg(not(miri))]
const COL_MAJOR_TILE_MAX_ROWS: usize = 512;
#[cfg(miri)]
const COL_MAJOR_TILE_MAX_ROWS: usize = 32;

/// Maximum feature count eligible for zero-allocation stack [`ColMajorView`] row-tile transpose
/// (`64` on native; `16` under Miri).
#[cfg(not(miri))]
const COL_MAJOR_TILE_MAX_COLS: usize = 64;
#[cfg(miri)]
const COL_MAJOR_TILE_MAX_COLS: usize = 16;

/// Sub-tile height for stack `RowMajor<f32> -> ColMajor<f32>` L1d transpose on narrow
/// [`ObliviousTree`] ensembles (`64 * 64 * 4 = 16 KiB` on native; `32 * 16 * 4 = 2 KiB` on Miri).
#[cfg(all(target_arch = "x86_64", not(miri)))]
const OBLIVIOUS_RM_TRANSPOSE_ROWS: usize = 64;
#[cfg(all(target_arch = "x86_64", miri))]
const OBLIVIOUS_RM_TRANSPOSE_ROWS: usize = 32;

/// Number of [`ObliviousTreeF32`] descriptors pre-cached on the stack per transposed chunk so
/// per-level `f64 -> f32` narrowing is paid once per chunk rather than once per 64-row sub-tile.
#[cfg(all(target_arch = "x86_64", not(miri)))]
const OBLIVIOUS_TRANSPOSE_ARR_CACHE: usize = 64;
#[cfg(all(target_arch = "x86_64", miri))]
const OBLIVIOUS_TRANSPOSE_ARR_CACHE: usize = 8;

/// Stack buffer capacity for L1d `RowMajor<f32> -> ColMajor<f32>` oblivious tile transpose.
#[cfg(target_arch = "x86_64")]
const OBLIVIOUS_RM_TRANSPOSE_BUF_LEN: usize = OBLIVIOUS_RM_TRANSPOSE_ROWS * COL_MAJOR_TILE_MAX_COLS;

/// Micro-batch stack [`ColMajorView`] transpose capacity (`16 * 65 = 1,040` elements).
const COL_MAJOR_MICRO_BUF_LEN: usize = COL_MAJOR_MICRO_ROWS * (COL_MAJOR_TILE_MAX_COLS + 1);

/// Medium-batch (`<= 64` rows) stack [`ColMajorView`] transpose capacity (`+1` stride slack
/// allows odd row strides on multiples of 8 to avoid L1d set conflicts and 4K aliasing stalls).
const COL_MAJOR_TILE_BUF_LEN: usize = COL_MAJOR_TILE_ROWS * (COL_MAJOR_TILE_MAX_COLS + 1);

/// Large-batch (`> 64` rows) L2-resident stack [`ColMajorView`] transpose stripe capacity
/// (`256 * 65 = 16,640` elements = `66.5 KiB` `f32` / `133.1 KiB` `f64` on native; `32 * 17`
/// under Miri), yielding `256..=512` rows per stripe across `1..=64` features so 2D L1d tree
/// batching always engages with zero heap allocation.
#[cfg(not(miri))]
const COL_MAJOR_STRIPE_BUF_LEN: usize = 256 * (COL_MAJOR_TILE_MAX_COLS + 1);
#[cfg(miri)]
const COL_MAJOR_STRIPE_BUF_LEN: usize = COL_MAJOR_TILE_MAX_ROWS * (COL_MAJOR_TILE_MAX_COLS + 1);

/// Minimum dynamic parallel chunk height (in rows) for guided work-claiming across heterogeneous
/// cores (`256` rows = 4×`INFER_ROW_TILE` keeps [`FlatArrayTree`] amortized and prevents false
/// sharing on `out`, while letting fast and slow cores finish within `<2%` tail skew).
#[cfg(not(miri))]
const PARALLEL_DYNAMIC_MIN_CHUNK: usize = 256;

/// Reduced minimum dynamic parallel chunk height under Miri.
#[cfg(miri)]
const PARALLEL_DYNAMIC_MIN_CHUNK: usize = 16;

/// Maximum worker chunk height (in rows) for L2-resident 2D tree-batch amortization (`2048` on
/// native; `32` under Miri).
#[cfg(not(miri))]
const MAX_CHUNK_AMORTIZE_ROWS: usize = 2048;
#[cfg(miri)]
const MAX_CHUNK_AMORTIZE_ROWS: usize = 32;

/// Tree batch width for 2D L1d-resident AVX2 `f32` cache tiling (`8` trees × `(1280 + 256)` bytes
/// = `12 KiB`, leaving `~20 KiB` of a standard `32 KiB` L1d cache for active row features and
/// outputs while amortizing flattening over the outer L2-resident row stripe).
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(super) const AVX2_F32_TREE_BATCH: usize = 8;
#[cfg(all(target_arch = "x86_64", miri))]
pub(super) const AVX2_F32_TREE_BATCH: usize = 2;

/// Computes the L1d-resident row sub-tile height for a 2D-tiled AVX2 `f32` tree batch from first
/// principles so `sub_tile * (n_cols * 4 + num_outputs * 8) + AVX2_F32_TREE_BATCH * 1536 <= 32 KiB`
/// across arbitrary feature widths `n_cols` and output arities `num_outputs` (rounded to a
/// multiple of the 16-row `2x8` AVX2 loop stride).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) const fn avx2_f32_l1d_sub_tile(n_cols: usize, num_outputs: usize) -> usize {
    #[cfg(miri)]
    {
        let _ = (n_cols, num_outputs);
        16
    }
    #[cfg(not(miri))]
    {
        const L1D_DATA_BUDGET_BYTES: usize = 32_768 - AVX2_F32_TREE_BATCH * (1280 + 256);
        let row_bytes = n_cols
            .saturating_mul(core::mem::size_of::<f32>())
            .saturating_add(num_outputs.saturating_mul(core::mem::size_of::<f64>()));
        let denom = if row_bytes == 0 { 1 } else { row_bytes };
        let raw = L1D_DATA_BUDGET_BYTES / denom;
        let clamped = if raw < INFER_ROW_TILE {
            INFER_ROW_TILE
        } else if raw > 512 {
            512
        } else {
            raw
        };
        clamped & !15
    }
}

/// Tree batch width cap for 2D L1d-resident general [`FlatArrayTree`] cache tiling (`f64`, wide
/// `ColMajor`, `Csr`, and non-AVX2 targets: up to `4` trees × `(1536 + 256)` bytes = `7 KiB`).
#[cfg(not(miri))]
const GENERAL_TREE_BATCH: usize = 4;
#[cfg(miri)]
const GENERAL_TREE_BATCH: usize = 2;

/// Tree batch width cap for 2D L1d-resident AVX2 `f32` [`ObliviousTree`] cache tiling.
#[cfg(all(target_arch = "x86_64", not(miri)))]
pub(super) const OBLIVIOUS_AVX2_TREE_BATCH: usize = 8;
#[cfg(all(target_arch = "x86_64", miri))]
pub(super) const OBLIVIOUS_AVX2_TREE_BATCH: usize = 2;

/// Computes the L1d-resident row sub-tile height for direct contiguous `ColMajor<f32>` AVX2
/// [`ObliviousTree`] batches (`sub_tile * (num_outputs * 8 + 8 * 4) <= 24 KiB`, 16-row aligned).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) const fn oblivious_col_major_f32_l1d_sub_tile(num_outputs: usize) -> usize {
    #[cfg(miri)]
    {
        let _ = num_outputs;
        16
    }
    #[cfg(not(miri))]
    {
        const L1D_COL_BUDGET_BYTES: usize = 24_576;
        let row_bytes = num_outputs
            .saturating_mul(core::mem::size_of::<f64>())
            .saturating_add(8 * core::mem::size_of::<f32>());
        let denom = if row_bytes == 0 { 1 } else { row_bytes };
        let raw = L1D_COL_BUDGET_BYTES / denom;
        let clamped = if raw < INFER_ROW_TILE {
            INFER_ROW_TILE
        } else if raw > 512 {
            512
        } else {
            raw
        };
        clamped & !15
    }
}

/// L1d tree working-set budget (`24 KiB` of a standard `32 KiB` L1d cache) for adaptive 2D
/// tree batching, reserving `>= 8 KiB` of L1d for active row features and output accumulators.
/// Compact `d <= 6` trees (`1.25–1.5 KiB`) batch `4..8` at a time, whereas large `d > 6` trees
/// (`> 24 KiB` active `TreeNode`s, e.g. `d12` Random Forest / ExtraTrees) stream `1` tree at a
/// time across the L2 row stripe without L1d/L2 thrashing.
#[cfg(not(miri))]
pub(super) const L1D_TREE_BATCH_BUDGET_BYTES: usize = 24_576;
#[cfg(miri)]
pub(super) const L1D_TREE_BATCH_BUDGET_BYTES: usize = 16_384;

/// Bounded branchless `cmov` lockstep burst depth (`6` levels beyond Top-6, covering `depth <= 12`
/// with zero early-leaf branch mispredictions or premature scalar fallback).
pub(super) const LOCKSTEP_BURST_LEVELS: usize = 6;

/// Returns the active byte footprint of `tree` during 2D sub-tiled traversal.
#[inline(always)]
pub(super) fn tree_batch_active_bytes(
    tree: &FlatTree,
    array_tree_bytes: usize,
    extra_leaf_table_bytes: usize,
) -> usize {
    let base = array_tree_bytes.saturating_add(extra_leaf_table_bytes);
    if tree.max_depth() <= ARRAY_TREE_MAX_DEPTH as u32 {
        base
    } else {
        base.saturating_add(ARRAY_TREE_MAX_LEAVES * core::mem::size_of::<u32>())
            .saturating_add(
                tree.nodes()
                    .len()
                    .saturating_mul(core::mem::size_of::<TreeNode>()),
            )
    }
}

/// Computes the L1d-resident row sub-tile height for a 2D-tiled general [`FlatArrayTree`] batch
/// (`sub_tile * (n_cols + num_outputs) * 8 + GENERAL_TREE_BATCH * 1792 <= 32 KiB`, octad-aligned).
#[inline]
const fn general_l1d_sub_tile(n_cols: usize, num_outputs: usize) -> usize {
    #[cfg(miri)]
    {
        let _ = (n_cols, num_outputs);
        16
    }
    #[cfg(not(miri))]
    {
        const L1D_DATA_BUDGET_BYTES: usize = 32_768 - GENERAL_TREE_BATCH * (1536 + 256);
        let row_bytes = n_cols
            .saturating_add(num_outputs)
            .saturating_mul(core::mem::size_of::<f64>());
        let denom = if row_bytes == 0 { 1 } else { row_bytes };
        let raw = L1D_DATA_BUDGET_BYTES / denom;
        let clamped = if raw < INFER_ROW_TILE {
            INFER_ROW_TILE
        } else if raw > 256 {
            256
        } else {
            raw
        };
        clamped & !7
    }
}

/// Minimum `(rows * trees)` work units before parallelizing batch traversal across [`ThreadPool`].
#[cfg(not(miri))]
const PARALLEL_EVAL_WORK: usize = 8_192;

/// Reduced parallel evaluation work threshold under Miri.
#[cfg(miri)]
const PARALLEL_EVAL_WORK: usize = 32;

/// Minimum matrix element count (`524_288` = `2 MiB` `f32` / `4 MiB` `f64`, ~`50-100 us` on one
/// core) before waking worker threads for upfront `±inf` input validation. Smaller matrices
/// validate sequentially in `3-15 us`, avoiding an extra parallel barrier before inference.
#[cfg(not(miri))]
const PREDICT_PARALLEL_VALIDATE_CELLS: usize = 524_288;

/// Reduced parallel validation threshold under Miri.
#[cfg(miri)]
const PREDICT_PARALLEL_VALIDATE_CELLS: usize = 64;

/// Minimum weighted node evaluations (`rows * weighted_depth`) per active parallel worker thread
/// for [`FlatTree`] batch prediction, keeping barrier wake and per-worker tree materialization
/// overhead small relative to compute without hardcoding host core counts.
#[cfg(not(miri))]
const PARALLEL_FLAT_WORK_PER_THREAD: usize = 350_000;

/// Reduced per-thread work quantum under Miri.
#[cfg(miri)]
const PARALLEL_FLAT_WORK_PER_THREAD: usize = 32;

/// Zero-copy per-row feature reader monomorphized over dense row-major, dense column-major,
/// and CSR sparse views.
pub(super) trait RowHandle: Copy {
    fn feature_f64(self, feat: usize) -> f64;
}

/// Thin zero-bounds-check per-row feature reader used exclusively inside validated pure-numerical
/// tree kernels after upfront verification that `row < matrix.n_rows()` and
/// `tree.n_features() <= matrix.feature_cols()`.
#[allow(unsafe_code)]
pub(super) trait FastRowHandle: Copy {
    /// Reads feature `feat` widened to `f64` without per-hop bounds checks.
    ///
    /// # Safety
    /// Caller must guarantee `feat < matrix.feature_cols()` for the originating matrix.
    unsafe fn feature_f64_unchecked(self, feat: usize) -> f64;
}

#[allow(unsafe_code)]
impl<T: FloatElement> FastRowHandle for &[T] {
    #[inline(always)]
    unsafe fn feature_f64_unchecked(self, feat: usize) -> f64 {
        debug_assert!(feat < self.len());
        // SAFETY: Caller guarantees `feat < self.len()`.
        unsafe { (*self.get_unchecked(feat)).to_f64() }
    }
}

/// Thin 8-byte pointer handle into one validated row of a [`RowMajorSource`].
///
/// Halves per-row register pressure (8 bytes vs 16-byte fat `&[T]`) across 8-row lockstep
/// traversal and eliminates 48 redundant feature bounds checks per octad.
pub(super) struct ThinRowPtr<'a, T: FloatElement> {
    ptr: *const T,
    _marker: PhantomData<&'a T>,
}

impl<T: FloatElement> Clone for ThinRowPtr<'_, T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: FloatElement> Copy for ThinRowPtr<'_, T> {}

#[allow(unsafe_code)]
impl<T: FloatElement> FastRowHandle for ThinRowPtr<'_, T> {
    #[inline(always)]
    unsafe fn feature_f64_unchecked(self, feat: usize) -> f64 {
        // SAFETY: `self.ptr` points to the start of a validated row of length `n_cols` inside
        // `RowMajorSource::data`, and caller guarantees `feat < n_cols`.
        let elem_ptr = unsafe { self.ptr.add(feat) };
        // SAFETY: `elem_ptr` points to an initialized `T` within the live `RowMajorSource::data` slice.
        let val = unsafe { *elem_ptr };
        val.to_f64()
    }
}

/// Sealed helper trait enabling zero-overhead compile-time specialization on `f32` vs `f64`
/// dense row-major and column-major buffers without changing [`FloatElement`].
trait PredictFloat: FloatElement {
    #[inline(always)]
    fn as_f32_slice(_slice: &[Self]) -> Option<&[f32]> {
        None
    }

    #[inline(always)]
    fn as_f64_slice(_slice: &[Self]) -> Option<&[f64]> {
        None
    }
}

impl PredictFloat for f32 {
    #[inline(always)]
    fn as_f32_slice(slice: &[Self]) -> Option<&[f32]> {
        Some(slice)
    }
}

impl PredictFloat for f64 {
    #[inline(always)]
    fn as_f64_slice(slice: &[Self]) -> Option<&[f64]> {
        Some(slice)
    }
}

/// Matrix abstraction providing `O(1)` zero-allocation [`RowHandle`]s and validated
/// [`FastRowHandle`]s for tiled batch inference.
#[allow(unsafe_code)]
pub(super) trait MatrixRows: Sync {
    type Row<'r>: RowHandle
    where
        Self: 'r;
    type FastRow<'r>: FastRowHandle
    where
        Self: 'r;

    fn n_rows(&self) -> usize;
    fn feature_cols(&self) -> usize;
    fn row(&self, r: usize) -> Self::Row<'_>;

    /// Fetches a validated fast handle for row `r`.
    ///
    /// # Safety
    /// Caller must guarantee `r < self.n_rows()`.
    unsafe fn fast_row(&self, r: usize) -> Self::FastRow<'_>;

    /// Fetches 4 consecutive validated fast row handles `r .. r + 4`.
    ///
    /// # Safety
    /// Caller must guarantee `r + 4 <= self.n_rows()`.
    #[inline(always)]
    unsafe fn fast_rows4(&self, r: usize) -> [Self::FastRow<'_>; 4] {
        core::array::from_fn(|lane| {
            // SAFETY: Caller guarantees `r + 4 <= self.n_rows()`, so `r + lane < self.n_rows()`.
            unsafe { self.fast_row(r + lane) }
        })
    }

    /// Fetches 8 consecutive validated fast row handles `r .. r + 8`.
    ///
    /// # Safety
    /// Caller must guarantee `r + 8 <= self.n_rows()`.
    #[inline(always)]
    unsafe fn fast_rows8(&self, r: usize) -> [Self::FastRow<'_>; 8] {
        core::array::from_fn(|lane| {
            // SAFETY: Caller guarantees `r + 8 <= self.n_rows()`, so `r + lane < self.n_rows()`.
            unsafe { self.fast_row(r + lane) }
        })
    }

    /// Preferred row-tile height for cache-resident evaluation and [`FlatArrayTree`] amortization.
    #[inline]
    fn preferred_row_tile(&self, _num_outputs: usize) -> usize {
        INFER_ROW_TILE
    }

    /// Returns `Some((data, n_cols))` iff this matrix is a contiguous row-major `f32` buffer.
    #[inline(always)]
    fn row_major_f32(&self) -> Option<(&[f32], usize)> {
        None
    }

    /// Returns `Some(col_slice)` of length `n_rows()` iff this matrix stores column `col` as a
    /// contiguous `f32` column slice (packed or strided `ColMajorView<f32>`).
    #[inline(always)]
    fn col_major_f32_col(&self, _col: usize) -> Option<&[f32]> {
        None
    }

    /// Returns `Some(col_slice)` of length `n_rows()` iff this matrix stores column `col` as a
    /// contiguous `f64` column slice (packed or strided `ColMajorView<f64>`).
    #[inline(always)]
    fn col_major_f64_col(&self, _col: usize) -> Option<&[f64]> {
        None
    }
}

impl<T: FloatElement> RowHandle for &[T] {
    #[inline(always)]
    fn feature_f64(self, feat: usize) -> f64 {
        self[feat].to_f64()
    }
}

pub(super) struct RowMajorSource<'a, T: FloatElement> {
    pub(super) data: &'a [T],
    pub(super) n_rows: usize,
    pub(super) n_cols: usize,
}

#[allow(unsafe_code)]
impl<T: PredictFloat> MatrixRows for RowMajorSource<'_, T> {
    type Row<'r>
        = &'r [T]
    where
        Self: 'r;
    type FastRow<'r>
        = ThinRowPtr<'r, T>
    where
        Self: 'r;

    #[inline(always)]
    fn n_rows(&self) -> usize {
        self.n_rows
    }

    #[inline(always)]
    fn feature_cols(&self) -> usize {
        self.n_cols
    }

    #[inline(always)]
    fn row(&self, r: usize) -> Self::Row<'_> {
        let start = r * self.n_cols;
        &self.data[start..start + self.n_cols]
    }

    #[inline(always)]
    unsafe fn fast_row(&self, r: usize) -> Self::FastRow<'_> {
        debug_assert!(r < self.n_rows);
        debug_assert!(
            self.n_rows
                .checked_mul(self.n_cols)
                .is_some_and(|n| n <= self.data.len())
        );
        // SAFETY: `RowMajorSource` invariants guarantee `data.len() >= n_rows * n_cols` and
        // caller guarantees `r < n_rows`, so `r * n_cols` is in bounds of `self.data`.
        let ptr = unsafe { self.data.as_ptr().add(r * self.n_cols) };
        ThinRowPtr {
            ptr,
            _marker: PhantomData,
        }
    }

    #[inline(always)]
    unsafe fn fast_rows4(&self, r: usize) -> [Self::FastRow<'_>; 4] {
        debug_assert!(r + 4 <= self.n_rows);
        let n = self.n_cols;
        // SAFETY: `r + 4 <= n_rows` and `data.len() >= n_rows * n_cols`, so `r * n` is in bounds.
        let base = unsafe { self.data.as_ptr().add(r * n) };
        core::array::from_fn(|lane| {
            // SAFETY: `r + lane < n_rows` and `data.len() >= n_rows * n_cols`.
            let ptr = unsafe { base.add(lane * n) };
            ThinRowPtr {
                ptr,
                _marker: PhantomData,
            }
        })
    }

    #[inline(always)]
    unsafe fn fast_rows8(&self, r: usize) -> [Self::FastRow<'_>; 8] {
        debug_assert!(r + 8 <= self.n_rows);
        let n = self.n_cols;
        // SAFETY: `r + 8 <= n_rows` and `data.len() >= n_rows * n_cols`, so `r * n` is in bounds.
        let base = unsafe { self.data.as_ptr().add(r * n) };
        core::array::from_fn(|lane| {
            // SAFETY: `r + lane < n_rows` and `data.len() >= n_rows * n_cols`.
            let ptr = unsafe { base.add(lane * n) };
            ThinRowPtr {
                ptr,
                _marker: PhantomData,
            }
        })
    }

    #[inline]
    fn preferred_row_tile(&self, num_outputs: usize) -> usize {
        #[cfg(miri)]
        {
            let _ = num_outputs;
            INFER_ROW_TILE
        }
        #[cfg(not(miri))]
        {
            let row_bytes = self.n_cols.saturating_mul(core::mem::size_of::<T>()).max(1);
            let out_bytes = num_outputs
                .saturating_mul(core::mem::size_of::<f64>())
                .max(1);
            // Size the stripe to stay L2-resident (~256 KiB features + <=32 KiB outputs) while
            // amortizing per-tree `FlatArrayTree` materialization across up to 2,048 rows.
            let max_by_feat = 262_144 / row_bytes;
            let max_by_out = 32_768 / out_bytes;
            let raw = max_by_feat.min(max_by_out).clamp(INFER_ROW_TILE, 2048);
            (raw / INFER_ROW_TILE) * INFER_ROW_TILE
        }
    }

    #[inline(always)]
    fn row_major_f32(&self) -> Option<(&[f32], usize)> {
        T::as_f32_slice(self.data).map(|s| (s, self.n_cols))
    }
}

#[derive(Clone, Copy)]
struct ColMajorContigRow<'a, T: FloatElement> {
    data: &'a [T],
    stride: usize,
    row: usize,
}

impl<T: FloatElement> RowHandle for ColMajorContigRow<'_, T> {
    #[inline(always)]
    fn feature_f64(self, feat: usize) -> f64 {
        self.data[feat * self.stride + self.row].to_f64()
    }
}

#[allow(unsafe_code)]
impl<T: FloatElement> FastRowHandle for ColMajorContigRow<'_, T> {
    #[inline(always)]
    unsafe fn feature_f64_unchecked(self, feat: usize) -> f64 {
        let idx = feat * self.stride + self.row;
        debug_assert!(idx < self.data.len());
        // SAFETY: `ColMajorContigSource` guarantees `data.len() == n_cols * n_rows`,
        // `self.row < n_rows == self.stride`, and caller guarantees `feat < n_cols`.
        unsafe { (*self.data.get_unchecked(idx)).to_f64() }
    }
}

struct ColMajorContigSource<'a, T: FloatElement> {
    data: &'a [T],
    n_rows: usize,
    n_cols: usize,
}

#[allow(unsafe_code)]
impl<T: PredictFloat> MatrixRows for ColMajorContigSource<'_, T> {
    type Row<'r>
        = ColMajorContigRow<'r, T>
    where
        Self: 'r;
    type FastRow<'r>
        = ColMajorContigRow<'r, T>
    where
        Self: 'r;

    #[inline(always)]
    fn n_rows(&self) -> usize {
        self.n_rows
    }

    #[inline(always)]
    fn feature_cols(&self) -> usize {
        self.n_cols
    }

    #[inline(always)]
    fn row(&self, r: usize) -> Self::Row<'_> {
        ColMajorContigRow {
            data: self.data,
            stride: self.n_rows,
            row: r,
        }
    }

    #[inline(always)]
    unsafe fn fast_row(&self, r: usize) -> Self::FastRow<'_> {
        self.row(r)
    }

    #[inline(always)]
    fn col_major_f32_col(&self, col: usize) -> Option<&[f32]> {
        let start = col * self.n_rows;
        T::as_f32_slice(&self.data[start..start + self.n_rows])
    }

    #[inline(always)]
    fn col_major_f64_col(&self, col: usize) -> Option<&[f64]> {
        let start = col * self.n_rows;
        T::as_f64_slice(&self.data[start..start + self.n_rows])
    }
}

#[derive(Clone, Copy)]
struct ColMajorStridedRow<'a, T: FloatElement> {
    view: ColMajorView<'a, T>,
    row: usize,
}

impl<T: FloatElement> RowHandle for ColMajorStridedRow<'_, T> {
    #[inline(always)]
    fn feature_f64(self, feat: usize) -> f64 {
        debug_assert!(self.row < self.view.n_rows() && feat < self.view.n_cols());
        self.view
            .get(self.row, feat)
            .map_or(0.0, FloatElement::to_f64)
    }
}

#[allow(unsafe_code)]
impl<T: FloatElement> FastRowHandle for ColMajorStridedRow<'_, T> {
    #[inline(always)]
    unsafe fn feature_f64_unchecked(self, feat: usize) -> f64 {
        self.feature_f64(feat)
    }
}

struct ColMajorStridedSource<'a, T: FloatElement> {
    view: ColMajorView<'a, T>,
}

#[allow(unsafe_code)]
impl<T: PredictFloat> MatrixRows for ColMajorStridedSource<'_, T> {
    type Row<'r>
        = ColMajorStridedRow<'r, T>
    where
        Self: 'r;
    type FastRow<'r>
        = ColMajorStridedRow<'r, T>
    where
        Self: 'r;

    #[inline(always)]
    fn n_rows(&self) -> usize {
        self.view.n_rows()
    }

    #[inline(always)]
    fn feature_cols(&self) -> usize {
        self.view.n_cols()
    }

    #[inline(always)]
    fn row(&self, r: usize) -> Self::Row<'_> {
        ColMajorStridedRow {
            view: self.view,
            row: r,
        }
    }

    #[inline(always)]
    unsafe fn fast_row(&self, r: usize) -> Self::FastRow<'_> {
        self.row(r)
    }

    #[inline(always)]
    fn col_major_f32_col(&self, col: usize) -> Option<&[f32]> {
        self.view.col(col).ok().and_then(T::as_f32_slice)
    }

    #[inline(always)]
    fn col_major_f64_col(&self, col: usize) -> Option<&[f64]> {
        self.view.col(col).ok().and_then(T::as_f64_slice)
    }
}

#[derive(Clone, Copy)]
struct CsrRowHandle<'a, T: FloatElement> {
    cols: &'a [u32],
    vals: &'a [T],
}

impl<T: FloatElement> RowHandle for CsrRowHandle<'_, T> {
    #[inline(always)]
    fn feature_f64(self, feat: usize) -> f64 {
        let target = feat as u32;
        match self.cols.binary_search(&target) {
            Ok(pos) => self.vals[pos].to_f64(),
            Err(_) => 0.0,
        }
    }
}

#[allow(unsafe_code)]
impl<T: FloatElement> FastRowHandle for CsrRowHandle<'_, T> {
    #[inline(always)]
    unsafe fn feature_f64_unchecked(self, feat: usize) -> f64 {
        self.feature_f64(feat)
    }
}

struct CsrSource<'a, T: FloatElement> {
    n_rows: usize,
    n_cols: usize,
    base: usize,
    indptr: &'a [usize],
    indices: &'a [u32],
    values: &'a [T],
}

#[allow(unsafe_code)]
impl<T: FloatElement> MatrixRows for CsrSource<'_, T> {
    type Row<'r>
        = CsrRowHandle<'r, T>
    where
        Self: 'r;
    type FastRow<'r>
        = CsrRowHandle<'r, T>
    where
        Self: 'r;

    #[inline(always)]
    fn n_rows(&self) -> usize {
        self.n_rows
    }

    #[inline(always)]
    fn feature_cols(&self) -> usize {
        self.n_cols
    }

    #[inline(always)]
    fn row(&self, r: usize) -> Self::Row<'_> {
        let start = self.indptr[r] - self.base;
        let end = self.indptr[r + 1] - self.base;
        CsrRowHandle {
            cols: &self.indices[start..end],
            vals: &self.values[start..end],
        }
    }

    #[inline(always)]
    unsafe fn fast_row(&self, r: usize) -> Self::FastRow<'_> {
        self.row(r)
    }
}

/// Overflow-safe exponential inverse link `exp(clamp(raw_margin, -500.0, 500.0))` for log-link
/// GLM objectives (`Poisson`, `Tweedie`), guaranteeing strictly positive finite `f64` outputs.
#[inline]
pub fn exp_link_f64(raw_margin: f64) -> f64 {
    raw_margin.clamp(-500.0, 500.0).exp()
}

/// Overflow-free max-shifted row-wise softmax in place.
#[inline]
fn softmax_in_place(scores: &mut [f64]) {
    let mut max_val = f64::NEG_INFINITY;
    for &s in scores.iter() {
        if s > max_val {
            max_val = s;
        }
    }
    let mut sum = 0.0_f64;
    for s in scores.iter_mut() {
        let e = (*s - max_val).exp();
        *s = e;
        sum += e;
    }
    if sum > 0.0 && sum.is_finite() {
        for s in scores.iter_mut() {
            *s /= sum;
        }
    }
}

/// Applies a scalar (`num_outputs == 1`) post-transform in place across a contiguous slice.
#[inline]
pub(super) fn apply_post_transform_scalar(post_transform: PostTransform, values: &mut [f64]) {
    match post_transform {
        PostTransform::Identity => {}
        PostTransform::Sigmoid => {
            for v in values.iter_mut() {
                *v = sigmoid_f64(*v);
            }
        }
        PostTransform::Exp => {
            for v in values.iter_mut() {
                *v = exp_link_f64(*v);
            }
        }
        PostTransform::Softmax => {
            debug_assert!(false, "PostTransform::Softmax requires num_outputs >= 3");
        }
    }
}

/// Applies `post_transform` in place to a single output vector of length `num_outputs`.
#[inline]
pub(super) fn apply_post_transform_row(post_transform: PostTransform, row_out: &mut [f64]) {
    match post_transform {
        PostTransform::Identity => {}
        PostTransform::Sigmoid => {
            for v in row_out.iter_mut() {
                *v = sigmoid_f64(*v);
            }
        }
        PostTransform::Exp => {
            for v in row_out.iter_mut() {
                *v = exp_link_f64(*v);
            }
        }
        PostTransform::Softmax => softmax_in_place(row_out),
    }
}

/// Evaluates one numerical split branchlessly given a non-infinite `val` (`finite` or `NaN`).
///
/// IEEE-754 guarantees `(val <= threshold)` and `(val < threshold)` are `false` for `NaN`, and
/// `val.is_nan()` is `false` for all finite values. Because `FlatTree::try_new` rejects `NaN` and
/// `-inf` thresholds (while permitting `+inf` for `{all finite} vs {NaN}` splits), this
/// expression is exact for every finite `f64` (including `-0.0`, `+0.0`, subnormals, `±f64::MAX`)
/// and unconditionally routes `NaN` via `node.default_left()`.
/// Evaluates one pure-numerical split comparison, specializing on `NO_NAN` (when the active
/// feature tile has been verified free of `NaN`s) to eliminate redundant `is_nan()` and
/// `default_left()` flag checks.
#[inline(always)]
fn step_numerical_val_mode<const CMP: u8, const NO_NAN: bool>(node: &TreeNode, val: f64) -> usize {
    let go_left = if NO_NAN {
        match CMP {
            NUM_CMP_LE => val <= node.threshold_or_value,
            NUM_CMP_LT => val < node.threshold_or_value,
            _ => {
                if node.is_strict_lt() {
                    val < node.threshold_or_value
                } else {
                    val <= node.threshold_or_value
                }
            }
        }
    } else {
        match CMP {
            NUM_CMP_LE => (val <= node.threshold_or_value) | (node.default_left() & val.is_nan()),
            NUM_CMP_LT => (val < node.threshold_or_value) | (node.default_left() & val.is_nan()),
            _ => {
                let cmp_left = if node.is_strict_lt() {
                    val < node.threshold_or_value
                } else {
                    val <= node.threshold_or_value
                };
                cmp_left | (node.default_left() & val.is_nan())
            }
        }
    };
    if go_left {
        node.left_child as usize
    } else {
        node.right_child_or_leaf_id as usize
    }
}

#[inline(always)]
fn step_numerical_val<const CMP: u8>(node: &TreeNode, val: f64) -> usize {
    step_numerical_val_mode::<CMP, false>(node, val)
}

/// Evaluates one categorical bitset split given a non-infinite `raw_val`, returning `None`
/// iff `raw_val` is a finite non-integer float (`v.fract() != 0.0`).
#[inline]
fn step_categorical_val_fast(node: &TreeNode, cat_bitsets: &[u64], raw_val: f64) -> Option<usize> {
    let go_left = if raw_val.is_nan() {
        node.default_left()
    } else {
        let v = canonicalize_f64(raw_val);
        if v.fract() != 0.0 {
            return None;
        }
        if v < 0.0 || v > f64::from(u32::MAX) {
            node.default_left()
        } else {
            let code = v as u32;
            let word_idx = (code >> 6) as usize;
            if word_idx >= usize::from(node.cat_bitset_words) {
                node.default_left()
            } else {
                let word = cat_bitsets[(node.cat_bitset_offset as usize) + word_idx];
                ((word >> (code & 63)) & 1) != 0
            }
        }
    };
    Some(if go_left {
        node.left_child as usize
    } else {
        node.right_child_or_leaf_id as usize
    })
}

/// Evaluates one numerical split with extended routing semantics (`FLAG_STRICT_LT` and/or
/// `FLAG_ZERO_AS_MISSING`, used exclusively for imported XGBoost / LightGBM trees).
#[inline(always)]
fn step_numerical_val_ext(node: &TreeNode, val: f64) -> usize {
    let is_missing =
        val.is_nan() || (node.is_zero_as_missing() && val.abs() <= LGB_ZERO_AS_MISSING_THRESHOLD);
    let go_left = if is_missing {
        node.default_left()
    } else if node.is_strict_lt() {
        val < node.threshold_or_value
    } else {
        val <= node.threshold_or_value
    };
    if go_left {
        node.left_child as usize
    } else {
        node.right_child_or_leaf_id as usize
    }
}

/// Evaluates one categorical split with extended routing semantics (`FLAG_CAT_RIGHT_BITSET`,
/// XGBoost `kCategorical` inverted right-going bitset where `NaN -> default_left` while any
/// non-`NaN` integer outside the right-going bitset, including `< 0` and OOB, routes left).
#[inline]
fn step_categorical_val_ext(node: &TreeNode, cat_bitsets: &[u64], raw_val: f64) -> Option<usize> {
    if !node.is_cat_right_bitset() {
        return step_categorical_val_fast(node, cat_bitsets, raw_val);
    }
    let go_left = if raw_val.is_nan() {
        node.default_left()
    } else {
        let v = canonicalize_f64(raw_val);
        if v.fract() != 0.0 {
            return None;
        }
        if v < 0.0 || v > f64::from(u32::MAX) {
            true
        } else {
            let code = v as u32;
            let word_idx = (code >> 6) as usize;
            let in_right = word_idx < usize::from(node.cat_bitset_words)
                && ((cat_bitsets[(node.cat_bitset_offset as usize) + word_idx] >> (code & 63)) & 1)
                    != 0;
            !in_right
        }
    };
    Some(if go_left {
        node.left_child as usize
    } else {
        node.right_child_or_leaf_id as usize
    })
}

/// Compact 16-byte internal split descriptor inside [`FlatArrayTree`].
#[derive(Clone, Copy)]
struct ArrayInternalSlot {
    threshold: f64,
    feature: u32,
    /// `true` iff `NaN` routes to the right child (`!node.default_left()`).
    default_right: bool,
    /// `true` iff this split uses strict `val < threshold` (`NODE_FLAG_STRICT_LT`) instead of `<=`.
    strict_lt: bool,
}

impl ArrayInternalSlot {
    /// Dummy split slot used to pad short-branch leaves downward to `max_depth`.
    ///
    /// Routes every finite `f64` (`val > +inf` and `val >= +inf` are both `false`) and `NaN`
    /// (`default_right == false`) to the left child, while all descendant leaf slots also carry
    /// the terminal leaf value.
    const DUMMY: Self = Self {
        threshold: f64::INFINITY,
        feature: 0,
        default_right: false,
        strict_lt: false,
    };
}

/// Zero-allocation L1d-resident complete binary tree array (`1536` bytes) for pure-numerical
/// trees (`<=`, `<`, or mixed) with `1 <= max_depth <= 6`.
///
/// Uses 1-indexed heap layout: slot `0` is unused padding, root lives at `internal[1]`, children
/// of slot `idx` live at `2 * idx` (left) and `2 * idx + 1` (right), and after exactly
/// `D = max_depth` branchless hops the terminal leaf value lives at `leaves[idx & ((1 << D) - 1)]`.
struct FlatArrayTree {
    internal: [ArrayInternalSlot; ARRAY_TREE_INTERNAL_SLOTS],
    leaves: [f64; ARRAY_TREE_MAX_LEAVES],
}

const _: () = {
    assert!(core::mem::size_of::<ArrayInternalSlot>() == 16);
    assert!(core::mem::size_of::<FlatArrayTree>() == 1536);
};

impl FlatArrayTree {
    #[inline]
    const fn empty() -> Self {
        Self {
            internal: [ArrayInternalSlot::DUMMY; ARRAY_TREE_INTERNAL_SLOTS],
            leaves: [0.0; ARRAY_TREE_MAX_LEAVES],
        }
    }

    /// Materializes a validated pure-numerical [`FlatTree`] with `1 <= max_depth <= 6` into
    /// `self`, padding any short-branch leaves downward so every root-to-leaf path executes
    /// exactly `max_depth` branchless hops.
    ///
    /// Returns `true` iff any materialized internal node routes `NaN` right (`!default_left()`).
    #[inline(never)]
    pub(super) fn load_from_flat_tree(
        &mut self,
        nodes: &[TreeNode],
        max_depth: usize,
        src_nodes: &mut [u32; ARRAY_TREE_MAX_HEAP_NODES],
    ) -> bool {
        debug_assert!((1..=ARRAY_TREE_MAX_DEPTH).contains(&max_depth));
        let num_leaves = 1usize << max_depth;
        src_nodes[1] = 0;
        let mut any_default_right = false;

        for h in 1..num_leaves {
            let src = src_nodes[h] as usize;
            let node = &nodes[src];
            let left_h = h << 1;
            let right_h = left_h + 1;
            let is_leaf = node.is_leaf();
            debug_assert!(!is_leaf || (node.feature == 0 && !node.is_strict_lt()));
            let default_right = (!is_leaf) & (!node.default_left());
            any_default_right |= default_right;
            self.internal[h] = ArrayInternalSlot {
                threshold: if is_leaf {
                    f64::INFINITY
                } else {
                    node.threshold_or_value
                },
                feature: node.feature,
                default_right,
                strict_lt: node.is_strict_lt(),
            };
            src_nodes[left_h] = if is_leaf { src as u32 } else { node.left_child };
            src_nodes[right_h] = if is_leaf {
                src as u32
            } else {
                node.right_child_or_leaf_id
            };
        }

        for (leaf_dst, &src) in self.leaves[..num_leaves]
            .iter_mut()
            .zip(&src_nodes[num_leaves..num_leaves + num_leaves])
        {
            let node = &nodes[src as usize];
            debug_assert!(node.is_leaf());
            *leaf_dst = node.threshold_or_value;
        }
        any_default_right
    }

    /// Materializes levels `0..6` of any validated pure-numerical [`FlatTree`] (`max_depth > 6`)
    /// into `self`, padding shallow branches (`depth <= 6`) down to depth 6 and writing the 64
    /// depth-6 node indices into `src_nodes[ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES]`.
    ///
    /// Returns `(cont_mask, any_default_right)`.
    #[inline(never)]
    pub(super) fn load_from_flat_tree_hybrid(
        &mut self,
        nodes: &[TreeNode],
        src_nodes: &mut [u32; ARRAY_TREE_MAX_HEAP_NODES],
    ) -> (u64, bool) {
        src_nodes[1] = 0;
        let mut any_default_right = false;

        for h in 1..ARRAY_TREE_INTERNAL_SLOTS {
            let src = src_nodes[h] as usize;
            let node = &nodes[src];
            let left_h = h << 1;
            let right_h = left_h + 1;
            let is_leaf = node.is_leaf();
            debug_assert!(!is_leaf || (node.feature == 0 && !node.is_strict_lt()));
            let default_right = (!is_leaf) & (!node.default_left());
            any_default_right |= default_right;
            self.internal[h] = ArrayInternalSlot {
                threshold: if is_leaf {
                    f64::INFINITY
                } else {
                    node.threshold_or_value
                },
                feature: node.feature,
                default_right,
                strict_lt: node.is_strict_lt(),
            };
            src_nodes[left_h] = if is_leaf { src as u32 } else { node.left_child };
            src_nodes[right_h] = if is_leaf {
                src as u32
            } else {
                node.right_child_or_leaf_id
            };
        }

        let mut cont_mask = 0u64;
        let leaf_src = &src_nodes[ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES];
        for (slot, (leaf_dst, &src)) in self.leaves.iter_mut().zip(leaf_src).enumerate() {
            let node = &nodes[src as usize];
            let is_leaf = node.is_leaf();
            *leaf_dst = if is_leaf {
                node.threshold_or_value
            } else {
                0.0
            };
            cont_mask |= u64::from(!is_leaf) << slot;
        }
        (cont_mask, any_default_right)
    }
}

/// Maps a validated finite-or-`+inf` `f64` split threshold to the exact `f32` threshold `t32`
/// such that for EVERY finite `v: f32`:
/// - `CMP == NUM_CMP_LE` (or `!strict_lt`): `(v <= t32) == (f64::from(v) <= threshold)`
/// - `CMP == NUM_CMP_LT` (or `strict_lt`):  `(v <= t32) == (f64::from(v) <  threshold)`
///
/// For `v = NaN`, both `v <= t32` and `v > t32` are `false`, matching IEEE-754 `f64` identically.
/// Branch-free IEEE-754 narrowing: because `±inf` inputs are rejected upfront, `f32::MAX` and
/// `f32::INFINITY` are equivalent for `v <= t32` on all finite `f32`, and `f32::MIN.next_down()`
/// equals `f32::NEG_INFINITY`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn narrow_threshold_f64_to_f32_le_const<const CMP: u8>(threshold: f64, strict_lt: bool) -> f32 {
    debug_assert!(!threshold.is_nan() && threshold != f64::NEG_INFINITY);
    let c = threshold as f32;
    let ok = match CMP {
        NUM_CMP_LE => f64::from(c) <= threshold,
        NUM_CMP_LT => f64::from(c) < threshold,
        _ => {
            if strict_lt {
                f64::from(c) < threshold
            } else {
                f64::from(c) <= threshold
            }
        }
    };
    // Branchless `c.next_down()` for any `c != -inf && !c.is_nan()` (when `c == -inf`,
    // `f64::from(-inf) <= threshold` and `< threshold` are both `true` since `threshold != -inf`,
    // so `ok == true` selects `bits` unconditionally):
    // - `±0.0` -> `-f32::from_bits(1)` (`0x8000_0001`)
    // - positive finite or `+inf` -> `bits - 1` (`+inf` -> `f32::MAX`)
    // - negative finite -> `bits + 1` (`f32::MIN` -> `-inf`)
    // Avoiding an early `if ok { return c; }` branch eliminates 50/50 branch mispredictions on
    // non-f32-exact `f64` thresholds (such as LightGBM histogram midpoints).
    let bits = c.to_bits();
    let step_bits = if (bits as i32) >= 0 {
        bits.wrapping_sub(1)
    } else {
        bits.wrapping_add(1)
    };
    let down_bits = if c == 0.0 { 0x8000_0001_u32 } else { step_bits };
    f32::from_bits(if ok { bits } else { down_bits })
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn narrow_threshold_f64_to_f32_le(threshold: f64, strict_lt: bool) -> f32 {
    if strict_lt {
        narrow_threshold_f64_to_f32_le_const::<NUM_CMP_LT>(threshold, true)
    } else {
        narrow_threshold_f64_to_f32_le_const::<NUM_CMP_LE>(threshold, false)
    }
}

/// 32-byte aligned, 1-indexed SoA complete binary tree (`1280` bytes) with exact narrowed `f32`
/// `<=` thresholds for AVX2 8-wide / 16-wide row-major `f32` traversal (`1 <= max_depth <= 6` or
/// Hybrid Top-6 levels `0..6` when `max_depth > 6`).
///
/// Because every finite `f32` comparison (`<=` or `<`) against any `f64` threshold narrows
/// losslessly (`0`-ULP exact) to a single `f32` `<=` threshold via
/// [`narrow_threshold_f64_to_f32_le`], uniform `<=`, uniform `<`, and mixed `<`/`<=` trees all
/// execute through the exact same branchless AVX2 kernel.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
pub(super) struct FlatArrayTreeF32 {
    pub(super) thresholds: [f32; ARRAY_TREE_INTERNAL_SLOTS],
    pub(super) features: [u32; ARRAY_TREE_INTERNAL_SLOTS],
    pub(super) def_right_mask: [u32; ARRAY_TREE_INTERNAL_SLOTS],
    pub(super) leaves: [f64; ARRAY_TREE_MAX_LEAVES],
}

#[cfg(target_arch = "x86_64")]
const _: () = {
    assert!(core::mem::size_of::<FlatArrayTreeF32>() == 1280);
    assert!(core::mem::align_of::<FlatArrayTreeF32>() == 32);
};

#[cfg(target_arch = "x86_64")]
impl FlatArrayTreeF32 {
    #[inline]
    pub(super) const fn empty() -> Self {
        Self {
            thresholds: [f32::INFINITY; ARRAY_TREE_INTERNAL_SLOTS],
            features: [0; ARRAY_TREE_INTERNAL_SLOTS],
            def_right_mask: [0; ARRAY_TREE_INTERNAL_SLOTS],
            leaves: [0.0; ARRAY_TREE_MAX_LEAVES],
        }
    }

    /// Materializes a validated pure-numerical [`FlatTree`] (`1 <= max_depth <= 6`) into `self`
    /// using `src_nodes` as BFS scratch and exact `0`-ULP narrowed `f32` `<=` thresholds,
    /// specialized on comparison operator `CMP` and `NO_NAN` (skipping `def_right_mask` writes
    /// when the active input batch contains no `NaN`s).
    ///
    /// Fuses the final internal level (`half..num_leaves`) with terminal leaf population directly
    /// into `self.leaves[0..num_leaves]`, avoiding `src_nodes[num_leaves..2*num_leaves]` writes
    /// and duplicate `nodes[...]` loads on padded short-branch leaves.
    ///
    /// # Safety
    /// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`] with
    /// `1 <= max_depth <= ARRAY_TREE_MAX_DEPTH`.
    #[allow(unsafe_code)]
    #[inline]
    pub(super) unsafe fn load_from_flat_tree_fast<const CMP: u8, const NO_NAN: bool>(
        &mut self,
        nodes: &[TreeNode],
        max_depth: usize,
        src_nodes: &mut [u32; ARRAY_TREE_MAX_HEAP_NODES],
    ) -> bool {
        debug_assert!((1..=ARRAY_TREE_MAX_DEPTH).contains(&max_depth));
        let num_leaves = 1usize << max_depth;
        let half = num_leaves >> 1;
        src_nodes[1] = 0;
        let mut any_default_right = false;

        for h in 1..half {
            // SAFETY: `h in 1..half <= 32 < ARRAY_TREE_MAX_HEAP_NODES`.
            let src = unsafe { *src_nodes.get_unchecked(h) } as usize;
            // SAFETY: Validated `FlatTree` root `0` and child indices are strictly `< nodes.len()`.
            let node = unsafe { nodes.get_unchecked(src) };
            let left_h = h << 1;
            let right_h = left_h + 1;
            let is_leaf = node.is_leaf();
            debug_assert!(!is_leaf || (node.feature == 0 && !node.is_strict_lt()));
            // Validated `FlatTree` guarantees every leaf value is finite (never `NaN` or `-inf`),
            // so narrowing unconditionally and selecting via `cmov` eliminates branch
            // mispredictions on asymmetric leaf-wise trees (e.g. LightGBM `num_leaves = 31`).
            let raw_thresh = narrow_threshold_f64_to_f32_le_const::<CMP>(
                node.threshold_or_value,
                node.is_strict_lt(),
            );
            let thresh = if is_leaf { f32::INFINITY } else { raw_thresh };
            // SAFETY: `h < half <= 32 < 64 == self.thresholds.len()`.
            unsafe { *self.thresholds.get_unchecked_mut(h) = thresh };
            // SAFETY: `h < 64 == self.features.len()`.
            unsafe { *self.features.get_unchecked_mut(h) = node.feature };
            if !NO_NAN {
                let default_right = (!is_leaf) & (!node.default_left());
                any_default_right |= default_right;
                let mask = if default_right { u32::MAX } else { 0 };
                // SAFETY: `h < 64 == self.def_right_mask.len()`.
                unsafe { *self.def_right_mask.get_unchecked_mut(h) = mask };
            }
            let lc = if is_leaf { src as u32 } else { node.left_child };
            let rc = if is_leaf {
                src as u32
            } else {
                node.right_child_or_leaf_id
            };
            // SAFETY: `left_h < num_leaves <= 64 < ARRAY_TREE_MAX_HEAP_NODES`.
            unsafe { *src_nodes.get_unchecked_mut(left_h) = lc };
            // SAFETY: `right_h < num_leaves <= 64 < ARRAY_TREE_MAX_HEAP_NODES`.
            unsafe { *src_nodes.get_unchecked_mut(right_h) = rc };
        }

        for h in half..num_leaves {
            // SAFETY: `h in half..num_leaves <= 64 < ARRAY_TREE_MAX_HEAP_NODES`.
            let src = unsafe { *src_nodes.get_unchecked(h) } as usize;
            // SAFETY: Validated `FlatTree` node index `< nodes.len()`.
            let node = unsafe { nodes.get_unchecked(src) };
            let slot = (h - half) << 1;
            let is_leaf = node.is_leaf();
            debug_assert!(!is_leaf || (node.feature == 0 && !node.is_strict_lt()));
            if is_leaf {
                // SAFETY: `h < num_leaves <= 64 == self.thresholds.len()`.
                unsafe { *self.thresholds.get_unchecked_mut(h) = f32::INFINITY };
                // SAFETY: `h < 64 == self.features.len()`.
                unsafe { *self.features.get_unchecked_mut(h) = 0 };
                if !NO_NAN {
                    // SAFETY: `h < 64 == self.def_right_mask.len()`.
                    unsafe { *self.def_right_mask.get_unchecked_mut(h) = 0 };
                }
                let lv = node.threshold_or_value;
                // SAFETY: `slot < num_leaves <= 64 == self.leaves.len()`.
                unsafe { *self.leaves.get_unchecked_mut(slot) = lv };
                // SAFETY: `slot + 1 < num_leaves <= 64 == self.leaves.len()`.
                unsafe { *self.leaves.get_unchecked_mut(slot + 1) = lv };
            } else {
                let thresh = narrow_threshold_f64_to_f32_le_const::<CMP>(
                    node.threshold_or_value,
                    node.is_strict_lt(),
                );
                // SAFETY: `h < 64 == self.thresholds.len()`.
                unsafe { *self.thresholds.get_unchecked_mut(h) = thresh };
                // SAFETY: `h < 64 == self.features.len()`.
                unsafe { *self.features.get_unchecked_mut(h) = node.feature };
                if !NO_NAN {
                    let default_right = !node.default_left();
                    any_default_right |= default_right;
                    let mask = if default_right { u32::MAX } else { 0 };
                    // SAFETY: `h < 64 == self.def_right_mask.len()`.
                    unsafe { *self.def_right_mask.get_unchecked_mut(h) = mask };
                }
                // SAFETY: Validated `FlatTree` internal node has valid `left_child < nodes.len()`.
                let left_node = unsafe { nodes.get_unchecked(node.left_child as usize) };
                // SAFETY: Validated `FlatTree` internal node has valid `right_child < nodes.len()`.
                let right_node =
                    unsafe { nodes.get_unchecked(node.right_child_or_leaf_id as usize) };
                debug_assert!(left_node.is_leaf() && right_node.is_leaf());
                // SAFETY: `slot < num_leaves <= 64 == self.leaves.len()`.
                unsafe { *self.leaves.get_unchecked_mut(slot) = left_node.threshold_or_value };
                // SAFETY: `slot + 1 < num_leaves <= 64 == self.leaves.len()`.
                unsafe { *self.leaves.get_unchecked_mut(slot + 1) = right_node.threshold_or_value };
            }
        }
        any_default_right
    }

    /// Branchless, `NO_NAN`-specialized Top-6 hybrid materializer for validated pure-numerical
    /// [`FlatTree`] (`max_depth > 6`), writing the 64 depth-6 continuation node indices into
    /// `cont_nodes`.
    ///
    /// # Safety
    /// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`] with
    /// `max_depth > ARRAY_TREE_MAX_DEPTH`.
    #[allow(unsafe_code)]
    #[inline]
    pub(super) unsafe fn load_from_flat_tree_hybrid_fast<const CMP: u8, const NO_NAN: bool>(
        &mut self,
        nodes: &[TreeNode],
        src_nodes: &mut [u32; ARRAY_TREE_MAX_HEAP_NODES],
        cont_nodes: &mut [u32; ARRAY_TREE_MAX_LEAVES],
    ) -> (u64, bool) {
        src_nodes[1] = 0;
        let mut any_default_right = false;

        for h in 1..ARRAY_TREE_INTERNAL_SLOTS {
            // SAFETY: `h in 1..64 < ARRAY_TREE_MAX_HEAP_NODES`.
            let src = unsafe { *src_nodes.get_unchecked(h) } as usize;
            // SAFETY: Validated `FlatTree` node index `< nodes.len()`.
            let node = unsafe { nodes.get_unchecked(src) };
            let left_h = h << 1;
            let right_h = left_h + 1;
            let is_leaf = node.is_leaf();
            debug_assert!(!is_leaf || (node.feature == 0 && !node.is_strict_lt()));
            let raw_thresh = narrow_threshold_f64_to_f32_le_const::<CMP>(
                node.threshold_or_value,
                node.is_strict_lt(),
            );
            let thresh = if is_leaf { f32::INFINITY } else { raw_thresh };
            // SAFETY: `h < 64 == self.thresholds.len()`.
            unsafe { *self.thresholds.get_unchecked_mut(h) = thresh };
            // SAFETY: `h < 64 == self.features.len()`.
            unsafe { *self.features.get_unchecked_mut(h) = node.feature };
            if !NO_NAN {
                let default_right = (!is_leaf) & (!node.default_left());
                any_default_right |= default_right;
                let mask = if default_right { u32::MAX } else { 0 };
                // SAFETY: `h < 64 == self.def_right_mask.len()`.
                unsafe { *self.def_right_mask.get_unchecked_mut(h) = mask };
            }
            let lc = if is_leaf { src as u32 } else { node.left_child };
            let rc = if is_leaf {
                src as u32
            } else {
                node.right_child_or_leaf_id
            };
            // SAFETY: `left_h < 128 == ARRAY_TREE_MAX_HEAP_NODES`.
            unsafe { *src_nodes.get_unchecked_mut(left_h) = lc };
            // SAFETY: `right_h < 128 == ARRAY_TREE_MAX_HEAP_NODES`.
            unsafe { *src_nodes.get_unchecked_mut(right_h) = rc };
        }

        let mut cont_mask = 0u64;
        for slot in 0..ARRAY_TREE_MAX_LEAVES {
            // SAFETY: `ARRAY_TREE_INTERNAL_SLOTS + slot < 128 == ARRAY_TREE_MAX_HEAP_NODES`.
            let src = unsafe { *src_nodes.get_unchecked(ARRAY_TREE_INTERNAL_SLOTS + slot) };
            // SAFETY: `slot < 64 == cont_nodes.len()`.
            unsafe { *cont_nodes.get_unchecked_mut(slot) = src };
            // SAFETY: Validated `FlatTree` node index `< nodes.len()`.
            let node = unsafe { nodes.get_unchecked(src as usize) };
            let is_leaf = node.is_leaf();
            // SAFETY: `slot < 64 == self.leaves.len()`.
            unsafe {
                *self.leaves.get_unchecked_mut(slot) = if is_leaf {
                    node.threshold_or_value
                } else {
                    0.0
                };
            }
            cont_mask |= u64::from(!is_leaf) << slot;
        }
        (cont_mask, any_default_right)
    }

    /// Materializes a validated pure-numerical [`FlatTree`] (`1 <= max_depth <= 6`) into `self`
    /// using `src_nodes` as BFS scratch and exact `0`-ULP narrowed `f32` `<=` thresholds.
    /// Returns `true` iff any materialized internal node routes `NaN` right.
    #[inline(never)]
    pub(super) fn load_from_flat_tree(
        &mut self,
        nodes: &[TreeNode],
        max_depth: usize,
        src_nodes: &mut [u32; ARRAY_TREE_MAX_HEAP_NODES],
    ) -> bool {
        debug_assert!((1..=ARRAY_TREE_MAX_DEPTH).contains(&max_depth));
        let num_leaves = 1usize << max_depth;
        src_nodes[1] = 0;
        let mut any_default_right = false;

        for h in 1..num_leaves {
            let src = src_nodes[h] as usize;
            let node = &nodes[src];
            let left_h = h << 1;
            let right_h = left_h + 1;
            let is_leaf = node.is_leaf();
            debug_assert!(!is_leaf || (node.feature == 0 && !node.is_strict_lt()));
            let default_right = (!is_leaf) & (!node.default_left());
            any_default_right |= default_right;
            self.thresholds[h] = if is_leaf {
                f32::INFINITY
            } else {
                narrow_threshold_f64_to_f32_le(node.threshold_or_value, node.is_strict_lt())
            };
            self.features[h] = node.feature;
            self.def_right_mask[h] = if default_right { u32::MAX } else { 0 };
            src_nodes[left_h] = if is_leaf { src as u32 } else { node.left_child };
            src_nodes[right_h] = if is_leaf {
                src as u32
            } else {
                node.right_child_or_leaf_id
            };
        }

        for (leaf_dst, &src) in self.leaves[..num_leaves]
            .iter_mut()
            .zip(&src_nodes[num_leaves..num_leaves + num_leaves])
        {
            let node = &nodes[src as usize];
            debug_assert!(node.is_leaf());
            *leaf_dst = node.threshold_or_value;
        }
        any_default_right
    }

    /// Materializes levels `0..6` of any validated pure-numerical [`FlatTree`] (`max_depth > 6`)
    /// into `self` with exact `0`-ULP narrowed `f32` `<=` thresholds, padding shallow branches
    /// (`depth <= 6`) down to depth 6 and writing the 64 depth-6 node indices into
    /// `src_nodes[ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES]`.
    ///
    /// Returns `(cont_mask, any_default_right)`.
    #[inline(never)]
    pub(super) fn load_from_flat_tree_hybrid(
        &mut self,
        nodes: &[TreeNode],
        src_nodes: &mut [u32; ARRAY_TREE_MAX_HEAP_NODES],
    ) -> (u64, bool) {
        src_nodes[1] = 0;
        let mut any_default_right = false;

        for h in 1..ARRAY_TREE_INTERNAL_SLOTS {
            let src = src_nodes[h] as usize;
            let node = &nodes[src];
            let left_h = h << 1;
            let right_h = left_h + 1;
            let is_leaf = node.is_leaf();
            debug_assert!(!is_leaf || (node.feature == 0 && !node.is_strict_lt()));
            let default_right = (!is_leaf) & (!node.default_left());
            any_default_right |= default_right;
            self.thresholds[h] = if is_leaf {
                f32::INFINITY
            } else {
                narrow_threshold_f64_to_f32_le(node.threshold_or_value, node.is_strict_lt())
            };
            self.features[h] = node.feature;
            self.def_right_mask[h] = if default_right { u32::MAX } else { 0 };
            src_nodes[left_h] = if is_leaf { src as u32 } else { node.left_child };
            src_nodes[right_h] = if is_leaf {
                src as u32
            } else {
                node.right_child_or_leaf_id
            };
        }

        let mut cont_mask = 0u64;
        let leaf_src = &src_nodes[ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES];
        for (slot, (leaf_dst, &src)) in self.leaves.iter_mut().zip(leaf_src).enumerate() {
            let node = &nodes[src as usize];
            let is_leaf = node.is_leaf();
            *leaf_dst = if is_leaf {
                node.threshold_or_value
            } else {
                0.0
            };
            cont_mask |= u64::from(!is_leaf) << slot;
        }
        (cont_mask, any_default_right)
    }
}

/// Populates `slot_lids[0..(1 << max_depth)]` from `src_nodes[(1 << max_depth)..(2 << max_depth)]`
/// for a complete `1 <= max_depth <= 6` [`FlatArrayTree`] / [`FlatArrayTreeF32`].
#[inline]
pub(super) fn populate_slot_leaf_ids_complete(
    nodes: &[TreeNode],
    max_depth: usize,
    src_nodes: &[u32; ARRAY_TREE_MAX_HEAP_NODES],
    slot_lids: &mut [u32; ARRAY_TREE_MAX_LEAVES],
) {
    let num_leaves = 1usize << max_depth;
    for (dst, &src) in slot_lids[..num_leaves]
        .iter_mut()
        .zip(&src_nodes[num_leaves..num_leaves + num_leaves])
    {
        let node = &nodes[src as usize];
        debug_assert!(node.is_leaf());
        *dst = node.right_child_or_leaf_id;
    }
}

/// Populates `slot_lids[0..64]` for early depth-`<= 6` leaves (`((cont_mask >> s) & 1) == 0`)
/// from `cont_nodes[0..64]`.
#[inline]
pub(super) fn populate_slot_leaf_ids_hybrid(
    nodes: &[TreeNode],
    cont_mask: u64,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    slot_lids: &mut [u32; ARRAY_TREE_MAX_LEAVES],
) {
    for (slot, (dst, &src)) in slot_lids.iter_mut().zip(cont_nodes).enumerate() {
        *dst = if ((cont_mask >> slot) & 1) == 0 {
            let node = &nodes[src as usize];
            debug_assert!(node.is_leaf());
            node.right_child_or_leaf_id
        } else {
            0
        };
    }
}

/// Accumulates `tree_probs[lid * num_outputs .. (lid + 1) * num_outputs]` into `row_out` in place
/// without short-slice runtime SIMD dispatch overhead.
#[inline(always)]
pub(super) fn acc_shared_probs_1(
    row_out: &mut [f64],
    lid: u32,
    tree_probs: &[f64],
    num_outputs: usize,
) {
    let base = (lid as usize) * num_outputs;
    let probs = &tree_probs[base..base + num_outputs];
    match num_outputs {
        2 => {
            row_out[0] += probs[0];
            row_out[1] += probs[1];
        }
        3 => {
            row_out[0] += probs[0];
            row_out[1] += probs[1];
            row_out[2] += probs[2];
        }
        4 => {
            row_out[0] += probs[0];
            row_out[1] += probs[1];
            row_out[2] += probs[2];
            row_out[3] += probs[3];
        }
        _ => {
            let (d_chunks, d_rem) = row_out.as_chunks_mut::<4>();
            let (s_chunks, s_rem) = probs.as_chunks::<4>();
            for (d, s) in d_chunks.iter_mut().zip(s_chunks) {
                d[0] += s[0];
                d[1] += s[1];
                d[2] += s[2];
                d[3] += s[3];
            }
            for (d, &s) in d_rem.iter_mut().zip(s_rem) {
                *d += s;
            }
        }
    }
}

/// Accumulates 8 rows of shared-topology leaf probability vectors into `out_8`
/// (`len == 8 * num_outputs`) with branch-free fixed-width inner loops for `K = 2, 3, 4` and
/// 4-wide SIMD chunks for general `K`.
#[inline(always)]
fn acc_shared_probs_8(out_8: &mut [f64], lids: &[u32; 8], tree_probs: &[f64], num_outputs: usize) {
    match num_outputs {
        2 => {
            let (rows2, _) = out_8.as_chunks_mut::<2>();
            let (table2, _) = tree_probs.as_chunks::<2>();
            for (row_out, &lid) in rows2.iter_mut().take(8).zip(lids) {
                let p = &table2[lid as usize];
                row_out[0] += p[0];
                row_out[1] += p[1];
            }
        }
        3 => {
            let (rows3, _) = out_8.as_chunks_mut::<3>();
            let (table3, _) = tree_probs.as_chunks::<3>();
            for (row_out, &lid) in rows3.iter_mut().take(8).zip(lids) {
                let p = &table3[lid as usize];
                row_out[0] += p[0];
                row_out[1] += p[1];
                row_out[2] += p[2];
            }
        }
        4 => {
            let (rows4, _) = out_8.as_chunks_mut::<4>();
            let (table4, _) = tree_probs.as_chunks::<4>();
            for (row_out, &lid) in rows4.iter_mut().take(8).zip(lids) {
                let p = &table4[lid as usize];
                row_out[0] += p[0];
                row_out[1] += p[1];
                row_out[2] += p[2];
                row_out[3] += p[3];
            }
        }
        _ => {
            for (row_out, &lid) in out_8.chunks_exact_mut(num_outputs).take(8).zip(lids) {
                acc_shared_probs_1(row_out, lid, tree_probs, num_outputs);
            }
        }
    }
}

/// Reusable per-worker stack scratch holding [`FlatArrayTree`], [`FlatArrayTreeF32`], its BFS
/// node-index mapping, slot leaf-ID mapping, and Hybrid Top-6 sparse-tail compaction buffers so
/// successive trees overwrite only active slots with zero per-tree stack zeroing or heap allocation.
pub(super) struct ArrayTreeScratch {
    tree: FlatArrayTree,
    #[cfg(target_arch = "x86_64")]
    pub(super) tree_f32: FlatArrayTreeF32,
    pub(super) src_nodes: [u32; ARRAY_TREE_MAX_HEAP_NODES],
    pub(super) slot_lids: [u32; ARRAY_TREE_MAX_LEAVES],
    pub(super) tile_vals: [f64; HYBRID_SUB_TILE],
    pub(super) tile_lids: [u32; HYBRID_SUB_TILE],
    pub(super) tail_rows: [u16; HYBRID_SUB_TILE],
    pub(super) tail_nodes: [u32; HYBRID_SUB_TILE],
}

impl ArrayTreeScratch {
    #[inline]
    pub(super) fn new() -> Self {
        Self {
            tree: FlatArrayTree::empty(),
            #[cfg(target_arch = "x86_64")]
            tree_f32: FlatArrayTreeF32::empty(),
            src_nodes: [0; ARRAY_TREE_MAX_HEAP_NODES],
            slot_lids: [0; ARRAY_TREE_MAX_LEAVES],
            tile_vals: [0.0; HYBRID_SUB_TILE],
            tile_lids: [0; HYBRID_SUB_TILE],
            tail_rows: [0; HYBRID_SUB_TILE],
            tail_nodes: [0; HYBRID_SUB_TILE],
        }
    }

    /// Materializes a validated pure-numerical [`FlatTree`] (`1 <= max_depth <= 6`) into the
    /// 32-byte aligned SoA [`FlatArrayTreeF32`] using exact `0`-ULP narrowed `f32` `<=`
    /// thresholds. Returns `true` iff any materialized internal node routes `NaN` right.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn load_from_flat_tree_f32(&mut self, nodes: &[TreeNode], max_depth: usize) -> bool {
        self.tree_f32
            .load_from_flat_tree(nodes, max_depth, &mut self.src_nodes)
    }

    /// Materializes levels `0..6` of a validated pure-numerical [`FlatTree`] (`max_depth > 6`)
    /// into `self.tree_f32` and `self.cont_nodes()`.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn load_from_flat_tree_hybrid_f32(&mut self, nodes: &[TreeNode]) -> (u64, bool) {
        self.tree_f32
            .load_from_flat_tree_hybrid(nodes, &mut self.src_nodes)
    }

    /// Materializes a validated pure-numerical [`FlatTree`] with `1 <= max_depth <= 6` into
    /// `self.tree`.
    #[inline]
    fn load_from_flat_tree(&mut self, nodes: &[TreeNode], max_depth: usize) -> bool {
        self.tree
            .load_from_flat_tree(nodes, max_depth, &mut self.src_nodes)
    }

    /// Materializes levels `0..6` of any validated pure-numerical [`FlatTree`] (`max_depth > 6`)
    /// into `self.tree` and `self.src_nodes[ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES]`.
    #[inline]
    fn load_from_flat_tree_hybrid(&mut self, nodes: &[TreeNode]) -> (u64, bool) {
        self.tree
            .load_from_flat_tree_hybrid(nodes, &mut self.src_nodes)
    }
}

/// Evaluates whether a validated `val` (`finite` or `NaN`) routes to the right child of a
/// [`FlatArrayTree`] split node whose threshold is non-`NaN` (`finite` or `+inf`).
///
/// - `ARRAY_MODE_LE_DEF_LEFT`: all slots use `<=` and route `NaN` left (`val > threshold`).
/// - `ARRAY_MODE_LE_MIXED_DEF`: all slots use `<=`, mixed `default_right`.
/// - `ARRAY_MODE_LT_DEF_LEFT`: all slots use `<` and route `NaN` left (`val >= threshold`).
/// - `ARRAY_MODE_LT_MIXED_DEF`: all slots use `<`, mixed `default_right`.
/// - `ARRAY_MODE_MIXED`: per-slot `strict_lt` and `default_right`.
#[inline(always)]
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn eval_array_go_right<const MODE: u8>(
    val: f64,
    threshold: f64,
    default_right: bool,
    strict_lt: bool,
) -> bool {
    match MODE {
        ARRAY_MODE_LE_DEF_LEFT => val > threshold,
        ARRAY_MODE_LE_MIXED_DEF => {
            if default_right {
                !(val <= threshold)
            } else {
                val > threshold
            }
        }
        ARRAY_MODE_LT_DEF_LEFT => val >= threshold,
        ARRAY_MODE_LT_MIXED_DEF => {
            if default_right {
                !(val < threshold)
            } else {
                val >= threshold
            }
        }
        _ => {
            if strict_lt {
                if default_right {
                    !(val < threshold)
                } else {
                    val >= threshold
                }
            } else if default_right {
                !(val <= threshold)
            } else {
                val > threshold
            }
        }
    }
}

/// Evaluates one branchless 1-indexed hop inside [`FlatArrayTree`].
///
/// # Safety
/// Caller must guarantee `idx < ARRAY_TREE_INTERNAL_SLOTS` (`64`) and
/// `arr.internal[idx].feature as usize < matrix.feature_cols()` for `row`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn step_array_slot<const MODE: u8, R: FastRowHandle>(
    arr: &FlatArrayTree,
    row: R,
    idx: usize,
) -> usize {
    debug_assert!(idx < ARRAY_TREE_INTERNAL_SLOTS);
    // SAFETY: Caller guarantees `idx < ARRAY_TREE_INTERNAL_SLOTS`.
    let slot = unsafe { arr.internal.get_unchecked(idx) };
    // SAFETY: Caller guarantees `slot.feature as usize < matrix.feature_cols()`.
    let val = unsafe { row.feature_f64_unchecked(slot.feature as usize) };
    let go_right =
        eval_array_go_right::<MODE>(val, slot.threshold, slot.default_right, slot.strict_lt);
    (idx << 1) | usize::from(go_right)
}

/// Traverses [`FlatArrayTree`] of exact compile-time depth `D` (`1..=6`) for 1 row, returning the
/// leaf slot index (`0..(1 << D)`).
///
/// # Safety
/// Caller must guarantee `1 <= D <= 6` and every materialized `arr.internal[1..(1<<D)].feature`
/// is `< matrix.feature_cols()` for `row`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn eval_array_tree_slot_1_const<const D: usize, const MODE: u8, R: FastRowHandle>(
    arr: &FlatArrayTree,
    row: R,
) -> usize {
    // SAFETY: `idx = 1 < 64` and caller guarantees feature bounds.
    let mut idx = unsafe { step_array_slot::<MODE, _>(arr, row, 1) };
    if D >= 2 {
        // SAFETY: `idx in 2..4 < 64` and caller guarantees feature bounds.
        idx = unsafe { step_array_slot::<MODE, _>(arr, row, idx) };
    }
    if D >= 3 {
        // SAFETY: `idx in 4..8 < 64` and caller guarantees feature bounds.
        idx = unsafe { step_array_slot::<MODE, _>(arr, row, idx) };
    }
    if D >= 4 {
        // SAFETY: `idx in 8..16 < 64` and caller guarantees feature bounds.
        idx = unsafe { step_array_slot::<MODE, _>(arr, row, idx) };
    }
    if D >= 5 {
        // SAFETY: `idx in 16..32 < 64` and caller guarantees feature bounds.
        idx = unsafe { step_array_slot::<MODE, _>(arr, row, idx) };
    }
    if D >= 6 {
        // SAFETY: `idx in 32..64 < 64` and caller guarantees feature bounds.
        idx = unsafe { step_array_slot::<MODE, _>(arr, row, idx) };
    }
    idx & ((1usize << D) - 1)
}

/// Traverses [`FlatArrayTree`] of exact compile-time depth `D` (`1..=6`) for 1 row.
///
/// # Safety
/// Caller must guarantee `1 <= D <= 6` and every materialized `arr.internal[1..(1<<D)].feature`
/// is `< matrix.feature_cols()` for `row`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn eval_array_tree_1_const<const D: usize, const MODE: u8, R: FastRowHandle>(
    arr: &FlatArrayTree,
    row: R,
) -> f64 {
    // SAFETY: Caller guarantees `1 <= D <= 6` and feature bounds for `row`.
    let slot = unsafe { eval_array_tree_slot_1_const::<D, MODE, _>(arr, row) };
    // SAFETY: `slot < (1 << D) <= 64 == arr.leaves.len()`.
    unsafe { *arr.leaves.get_unchecked(slot) }
}

/// Advances 4 rows by one level inside [`FlatArrayTree`].
///
/// # Safety
/// Caller must guarantee every materialized internal slot feature is in bounds of `rows` and
/// every `idx[k] < ARRAY_TREE_INTERNAL_SLOTS`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn step_array_level_4<const MODE: u8, R: FastRowHandle>(
    arr: &FlatArrayTree,
    idx: &mut [usize; 4],
    rows: &[R; 4],
) {
    // SAFETY: Caller guarantees `idx[0] < 64` and feature bounds for `rows[0]`.
    idx[0] = unsafe { step_array_slot::<MODE, _>(arr, rows[0], idx[0]) };
    // SAFETY: Caller guarantees `idx[1] < 64` and feature bounds for `rows[1]`.
    idx[1] = unsafe { step_array_slot::<MODE, _>(arr, rows[1], idx[1]) };
    // SAFETY: Caller guarantees `idx[2] < 64` and feature bounds for `rows[2]`.
    idx[2] = unsafe { step_array_slot::<MODE, _>(arr, rows[2], idx[2]) };
    // SAFETY: Caller guarantees `idx[3] < 64` and feature bounds for `rows[3]`.
    idx[3] = unsafe { step_array_slot::<MODE, _>(arr, rows[3], idx[3]) };
}

/// Traverses [`FlatArrayTree`] of exact compile-time depth `D` (`1..=6`) for 4 rows in lockstep,
/// returning their leaf slot indices (`0..(1 << D)`).
///
/// # Safety
/// Caller must guarantee `1 <= D <= 6` and every materialized `arr.internal[1..(1<<D)].feature`
/// is in bounds of `rows`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn eval_array_tree_slots_4_const<const D: usize, const MODE: u8, R: FastRowHandle>(
    arr: &FlatArrayTree,
    rows: [R; 4],
) -> [usize; 4] {
    let root = arr.internal[1];
    let feat0 = root.feature as usize;
    let thresh0 = root.threshold;
    let dr0 = root.default_right;
    let lt0 = root.strict_lt;

    let mut idx = [0usize; 4];
    for (slot_idx, &row) in idx.iter_mut().zip(&rows) {
        // SAFETY: Caller guarantees `feat0 < matrix.feature_cols()`.
        let val = unsafe { row.feature_f64_unchecked(feat0) };
        *slot_idx = 2 | usize::from(eval_array_go_right::<MODE>(val, thresh0, dr0, lt0));
    }

    if D >= 2 {
        // SAFETY: Every `idx[k]` is in `2..4 < 64` and feature bounds hold.
        unsafe { step_array_level_4::<MODE, _>(arr, &mut idx, &rows) };
    }
    if D >= 3 {
        // SAFETY: Every `idx[k]` is in `4..8 < 64` and feature bounds hold.
        unsafe { step_array_level_4::<MODE, _>(arr, &mut idx, &rows) };
    }
    if D >= 4 {
        // SAFETY: Every `idx[k]` is in `8..16 < 64` and feature bounds hold.
        unsafe { step_array_level_4::<MODE, _>(arr, &mut idx, &rows) };
    }
    if D >= 5 {
        // SAFETY: Every `idx[k]` is in `16..32 < 64` and feature bounds hold.
        unsafe { step_array_level_4::<MODE, _>(arr, &mut idx, &rows) };
    }
    if D >= 6 {
        // SAFETY: Every `idx[k]` is in `32..64 < 64` and feature bounds hold.
        unsafe { step_array_level_4::<MODE, _>(arr, &mut idx, &rows) };
    }

    let leaf_mask = (1usize << D) - 1;
    [
        idx[0] & leaf_mask,
        idx[1] & leaf_mask,
        idx[2] & leaf_mask,
        idx[3] & leaf_mask,
    ]
}

/// Traverses [`FlatArrayTree`] of exact compile-time depth `D` (`1..=6`) for 4 rows in lockstep.
///
/// # Safety
/// Caller must guarantee `1 <= D <= 6` and every materialized `arr.internal[1..(1<<D)].feature`
/// is in bounds of `rows`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn eval_array_tree_4_const<const D: usize, const MODE: u8, R: FastRowHandle>(
    arr: &FlatArrayTree,
    rows: [R; 4],
) -> [f64; 4] {
    // SAFETY: Caller guarantees `1 <= D <= 6` and feature bounds for `rows`.
    let slots = unsafe { eval_array_tree_slots_4_const::<D, MODE, _>(arr, rows) };
    // SAFETY: `slots[0] < 64 == arr.leaves.len()`.
    let v0 = unsafe { *arr.leaves.get_unchecked(slots[0]) };
    // SAFETY: `slots[1] < 64 == arr.leaves.len()`.
    let v1 = unsafe { *arr.leaves.get_unchecked(slots[1]) };
    // SAFETY: `slots[2] < 64 == arr.leaves.len()`.
    let v2 = unsafe { *arr.leaves.get_unchecked(slots[2]) };
    // SAFETY: `slots[3] < 64 == arr.leaves.len()`.
    let v3 = unsafe { *arr.leaves.get_unchecked(slots[3]) };
    [v0, v1, v2, v3]
}

/// Advances 8 rows by one level inside [`FlatArrayTree`].
///
/// # Safety
/// Caller must guarantee every materialized internal slot feature is in bounds of `rows` and
/// every `idx[k] < ARRAY_TREE_INTERNAL_SLOTS`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn step_array_level_8<const MODE: u8, R: FastRowHandle>(
    arr: &FlatArrayTree,
    idx: &mut [usize; 8],
    rows: &[R; 8],
) {
    for lane in 0..8 {
        // SAFETY: Caller guarantees `idx[lane] < 64` and feature bounds for `rows[lane]`.
        idx[lane] = unsafe { step_array_slot::<MODE, _>(arr, rows[lane], idx[lane]) };
    }
}

/// Traverses [`FlatArrayTree`] of exact compile-time depth `D` (`1..=6`) for 8 rows in lockstep,
/// returning their leaf slot indices (`0..(1 << D)`).
///
/// # Safety
/// Caller must guarantee `1 <= D <= 6` and every materialized `arr.internal[1..(1<<D)].feature`
/// is in bounds of `rows`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn eval_array_tree_slots_8_const<const D: usize, const MODE: u8, R: FastRowHandle>(
    arr: &FlatArrayTree,
    rows: [R; 8],
) -> [usize; 8] {
    let root = arr.internal[1];
    let feat0 = root.feature as usize;
    let thresh0 = root.threshold;
    let dr0 = root.default_right;
    let lt0 = root.strict_lt;

    let mut idx = [0usize; 8];
    for (slot_idx, &row) in idx.iter_mut().zip(&rows) {
        // SAFETY: Caller guarantees `feat0 < matrix.feature_cols()`.
        let val = unsafe { row.feature_f64_unchecked(feat0) };
        *slot_idx = 2 | usize::from(eval_array_go_right::<MODE>(val, thresh0, dr0, lt0));
    }

    if D >= 2 {
        // SAFETY: Every `idx[k]` is in `2..4 < 64` and feature bounds hold.
        unsafe { step_array_level_8::<MODE, _>(arr, &mut idx, &rows) };
    }
    if D >= 3 {
        // SAFETY: Every `idx[k]` is in `4..8 < 64` and feature bounds hold.
        unsafe { step_array_level_8::<MODE, _>(arr, &mut idx, &rows) };
    }
    if D >= 4 {
        // SAFETY: Every `idx[k]` is in `8..16 < 64` and feature bounds hold.
        unsafe { step_array_level_8::<MODE, _>(arr, &mut idx, &rows) };
    }
    if D >= 5 {
        // SAFETY: Every `idx[k]` is in `16..32 < 64` and feature bounds hold.
        unsafe { step_array_level_8::<MODE, _>(arr, &mut idx, &rows) };
    }
    if D >= 6 {
        // SAFETY: Every `idx[k]` is in `32..64 < 64` and feature bounds hold.
        unsafe { step_array_level_8::<MODE, _>(arr, &mut idx, &rows) };
    }

    let leaf_mask = (1usize << D) - 1;
    core::array::from_fn(|k| idx[k] & leaf_mask)
}

/// Traverses [`FlatArrayTree`] of exact compile-time depth `D` (`1..=6`) for 8 rows in lockstep.
///
/// # Safety
/// Caller must guarantee `1 <= D <= 6` and every materialized `arr.internal[1..(1<<D)].feature`
/// is in bounds of `rows`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn eval_array_tree_8_const<const D: usize, const MODE: u8, R: FastRowHandle>(
    arr: &FlatArrayTree,
    rows: [R; 8],
) -> [f64; 8] {
    // SAFETY: Caller guarantees `1 <= D <= 6` and feature bounds for `rows`.
    let slots = unsafe { eval_array_tree_slots_8_const::<D, MODE, _>(arr, rows) };
    core::array::from_fn(|k| {
        // SAFETY: `slots[k] < 64 == arr.leaves.len()`.
        unsafe { *arr.leaves.get_unchecked(slots[k]) }
    })
}

/// Traverses levels `0..6` of [`FlatArrayTree`] for 1 row, returning the depth-6 slot index
/// (`0..64`).
///
/// # Safety
/// Caller must guarantee every materialized `arr.internal[1..64].feature` is in bounds of `row`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn eval_array_tree_6_slot_1<const MODE: u8, R: FastRowHandle>(
    arr: &FlatArrayTree,
    row: R,
) -> usize {
    // SAFETY: Caller guarantees feature bounds for `row`.
    unsafe { eval_array_tree_slot_1_const::<6, MODE, _>(arr, row) }
}

/// Traverses levels `0..6` of [`FlatArrayTree`] for 4 rows in lockstep, returning their depth-6
/// slot indices (`0..64`).
///
/// # Safety
/// Caller must guarantee every materialized `arr.internal[1..64].feature` is in bounds of `rows`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn eval_array_tree_6_slots_4<const MODE: u8, R: FastRowHandle>(
    arr: &FlatArrayTree,
    rows: [R; 4],
) -> [usize; 4] {
    // SAFETY: Caller guarantees feature bounds for `rows`.
    unsafe { eval_array_tree_slots_4_const::<6, MODE, _>(arr, rows) }
}

/// Traverses levels `0..6` of [`FlatArrayTree`] for 8 rows in lockstep, returning their depth-6
/// slot indices (`0..64`).
///
/// # Safety
/// Caller must guarantee every materialized `arr.internal[1..64].feature` is in bounds of `rows`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn eval_array_tree_6_slots_8<const MODE: u8, R: FastRowHandle>(
    arr: &FlatArrayTree,
    rows: [R; 8],
) -> [usize; 8] {
    // SAFETY: Caller guarantees feature bounds for `rows`.
    unsafe { eval_array_tree_slots_8_const::<6, MODE, _>(arr, rows) }
}

/// Finishes numerical traversal starting from a validated node index `idx`, returning a reference
/// to the terminal leaf [`TreeNode`] without per-hop node or feature bounds checks.
///
/// # Safety
/// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`],
/// `idx < nodes.len()`, and `tree.n_features() <= matrix.feature_cols()` for `row`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn finish_numerical_leaf_node_from_idx_unchecked<const CMP: u8, R: FastRowHandle>(
    nodes: &[TreeNode],
    mut idx: usize,
    row: R,
) -> &TreeNode {
    loop {
        debug_assert!(idx < nodes.len());
        // SAFETY: `FlatTree::try_new` validates every child index `< nodes.len()`, and caller
        // guarantees initial `idx < nodes.len()`.
        let node = unsafe { nodes.get_unchecked(idx) };
        if node.is_leaf() {
            return node;
        }
        // SAFETY: `FlatTree::try_new` validates `node.feature < tree.n_features() <= feature_cols`.
        let val = unsafe { row.feature_f64_unchecked(node.feature as usize) };
        idx = step_numerical_val::<CMP>(node, val);
    }
}

/// Finishes numerical traversal starting from a validated node index `idx`, returning the
/// terminal leaf value without per-hop node or feature bounds checks.
///
/// # Safety
/// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`],
/// `idx < nodes.len()`, and `tree.n_features() <= matrix.feature_cols()` for `row`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn finish_numerical_val_from_idx_unchecked<const CMP: u8, R: FastRowHandle>(
    nodes: &[TreeNode],
    idx: usize,
    row: R,
) -> f64 {
    // SAFETY: Caller guarantees validated `nodes`, `idx < nodes.len()`, and feature bounds.
    let leaf = unsafe { finish_numerical_leaf_node_from_idx_unchecked::<CMP, _>(nodes, idx, row) };
    leaf.threshold_or_value
}

/// Finishes numerical traversal starting from a validated known-internal node `idx`, returning a
/// reference to the terminal leaf [`TreeNode`].
///
/// # Safety
/// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`],
/// `idx < nodes.len()` with `!nodes[idx].is_leaf()`, and `tree.n_features() <= matrix.feature_cols()`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn finish_numerical_leaf_node_from_internal<const CMP: u8, R: FastRowHandle>(
    nodes: &[TreeNode],
    idx: usize,
    row: R,
) -> &TreeNode {
    debug_assert!(idx < nodes.len());
    // SAFETY: Caller guarantees `idx < nodes.len()`.
    let first = unsafe { nodes.get_unchecked(idx) };
    debug_assert!(!first.is_leaf());
    // SAFETY: `FlatTree::try_new` validates `first.feature < tree.n_features() <= feature_cols`.
    let val = unsafe { row.feature_f64_unchecked(first.feature as usize) };
    let cur = step_numerical_val::<CMP>(first, val);
    // SAFETY: `FlatTree::try_new` validates every child index `< nodes.len()`.
    unsafe { finish_numerical_leaf_node_from_idx_unchecked::<CMP, _>(nodes, cur, row) }
}

/// Finishes numerical traversal starting from a validated known-internal node `idx`, returning
/// the terminal leaf value without a redundant initial `is_leaf()` branch or bounds checks.
///
/// # Safety
/// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`],
/// `idx < nodes.len()` with `!nodes[idx].is_leaf()`, and `tree.n_features() <= matrix.feature_cols()`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn finish_numerical_from_internal<const CMP: u8, R: FastRowHandle>(
    nodes: &[TreeNode],
    idx: usize,
    row: R,
) -> f64 {
    // SAFETY: Caller guarantees validated `nodes`, internal `idx < nodes.len()`, and feature bounds.
    let leaf = unsafe { finish_numerical_leaf_node_from_internal::<CMP, _>(nodes, idx, row) };
    leaf.threshold_or_value
}

/// Finishes numerical traversal starting from node index `idx`, returning the terminal leaf node.
#[inline(always)]
fn finish_numerical_leaf_from_idx<const CMP: u8, R: RowHandle>(
    nodes: &[TreeNode],
    mut idx: usize,
    row: R,
) -> TreeNode {
    loop {
        let node = &nodes[idx];
        if node.is_leaf() {
            return *node;
        }
        idx = step_numerical_val::<CMP>(node, row.feature_f64(node.feature as usize));
    }
}

/// Finishes 4-row lockstep numerical traversal starting from validated node indices `idx`,
/// keeping all 4 pointer chains overlapping via branchless `cmov` leaf self-loops across a bounded
/// `LOCKSTEP_BURST_LEVELS` window before finishing any ultra-deep stragglers individually.
///
/// # Safety
/// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`], every
/// `idx[k] < nodes.len()`, and `tree.n_features() <= matrix.feature_cols()` for `rows`.
#[allow(unsafe_code)]
#[inline]
unsafe fn finish_numerical_leaf_nodes_4_from_idx<const CMP: u8, R: FastRowHandle>(
    nodes: &[TreeNode],
    mut idx: [usize; 4],
    rows: [R; 4],
) -> [&TreeNode; 4] {
    for _ in 0..LOCKSTEP_BURST_LEVELS {
        let ns: [&TreeNode; 4] = core::array::from_fn(|k| {
            // SAFETY: Validated `FlatTree` child indices, caller initial `idx[k]`, and leaf
            // self-loops all preserve `idx[k] < nodes.len()`.
            unsafe { nodes.get_unchecked(idx[k]) }
        });
        let all_leaf = ns[0].flags & ns[1].flags & ns[2].flags & ns[3].flags;
        if (all_leaf & NODE_FLAG_IS_LEAF) != 0 {
            return ns;
        }
        for k in 0..4 {
            let node = ns[k];
            // SAFETY: `FlatTree::try_new` guarantees `node.feature == 0 < 1 <= feature_cols` on
            // leaves and `node.feature < tree.n_features() <= feature_cols` on internal nodes.
            let val = unsafe { rows[k].feature_f64_unchecked(node.feature as usize) };
            let next = step_numerical_val::<CMP>(node, val);
            idx[k] = if node.is_leaf() { idx[k] } else { next };
        }
    }
    core::array::from_fn(|k| {
        // SAFETY: `idx[k] < nodes.len()` and validated `FlatTree` feature bounds hold for lane `k`.
        unsafe { finish_numerical_leaf_node_from_idx_unchecked::<CMP, _>(nodes, idx[k], rows[k]) }
    })
}

/// Finishes 4-row lockstep numerical traversal starting from validated node indices `idx`.
///
/// # Safety
/// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`], every
/// `idx[k] < nodes.len()`, and `tree.n_features() <= matrix.feature_cols()` for `rows`.
#[allow(unsafe_code)]
#[inline]
unsafe fn finish_numerical_4_from_idx<const CMP: u8, R: FastRowHandle>(
    nodes: &[TreeNode],
    idx: [usize; 4],
    rows: [R; 4],
) -> [f64; 4] {
    // SAFETY: Caller guarantees validated `nodes`, `idx[k] < nodes.len()`, and feature bounds.
    let leaves = unsafe { finish_numerical_leaf_nodes_4_from_idx::<CMP, _>(nodes, idx, rows) };
    leaves.map(|n| n.threshold_or_value)
}

/// Traverses a fast-numerical tree for one validated row, returning the terminal leaf value.
#[inline]
fn eval_tree_numerical_1<const CMP: u8, R: RowHandle>(nodes: &[TreeNode], row: R) -> f64 {
    let mut idx = 0usize;
    loop {
        let node = &nodes[idx];
        if node.is_leaf() {
            return node.threshold_or_value;
        }
        idx = step_numerical_val::<CMP>(node, row.feature_f64(node.feature as usize));
    }
}

/// Traverses a validated fast-numerical tree (`<=`, `<`, or mixed) for one row.
#[inline]
fn eval_tree_numerical_1_auto<R: RowHandle>(tree: &FlatTree, row: R) -> f64 {
    let nodes = tree.nodes();
    match tree_num_cmp_mode(tree) {
        NUM_CMP_LE => eval_tree_numerical_1::<NUM_CMP_LE, _>(nodes, row),
        NUM_CMP_LT => eval_tree_numerical_1::<NUM_CMP_LT, _>(nodes, row),
        _ => eval_tree_numerical_1::<NUM_CMP_MIXED, _>(nodes, row),
    }
}

/// Traverses a fast-numerical tree for four validated rows simultaneously in lockstep to overlap
/// four independent cache-line pointer chains and branchless `cmov` evaluations in flight.
///
/// # Safety
/// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`] and
/// `tree.n_features() <= matrix.feature_cols()` for `rows`.
#[allow(unsafe_code)]
#[inline]
unsafe fn eval_tree_numerical_leaf_nodes_4<const CMP: u8, R: FastRowHandle>(
    nodes: &[TreeNode],
    rows: [R; 4],
) -> [&TreeNode; 4] {
    // SAFETY: Validated `FlatTree` always has `nodes.len() >= 1`.
    let root = unsafe { nodes.get_unchecked(0) };
    if root.is_leaf() {
        return [root; 4];
    }
    let feat0 = root.feature as usize;
    let idx: [usize; 4] = core::array::from_fn(|k| {
        // SAFETY: `FlatTree::try_new` validates `feat0 < tree.n_features() <= feature_cols`.
        let val = unsafe { rows[k].feature_f64_unchecked(feat0) };
        step_numerical_val::<CMP>(root, val)
    });
    // SAFETY: Validated `FlatTree` child indices and caller bounds hold.
    unsafe { finish_numerical_leaf_nodes_4_from_idx::<CMP, _>(nodes, idx, rows) }
}

/// Traverses a fast-numerical tree for four validated rows simultaneously in lockstep.
///
/// # Safety
/// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`] and
/// `tree.n_features() <= matrix.feature_cols()` for `rows`.
#[allow(unsafe_code)]
#[inline]
unsafe fn eval_tree_numerical_4<const CMP: u8, R: FastRowHandle>(
    nodes: &[TreeNode],
    rows: [R; 4],
) -> [f64; 4] {
    // SAFETY: Caller guarantees validated `nodes` and feature bounds for `rows`.
    let leaves = unsafe { eval_tree_numerical_leaf_nodes_4::<CMP, _>(nodes, rows) };
    leaves.map(|n| n.threshold_or_value)
}

/// Finishes 8-row lockstep numerical traversal starting from validated node indices `idx`,
/// keeping all 8 pointer chains overlapping via branchless `cmov` leaf self-loops across
/// `LOCKSTEP_BURST_LEVELS` (`6` levels, covering `depth <= 12` after Top-6) before finishing any
/// deeper stragglers individually.
///
/// Fuses the `all_leaf` termination check into the single 8-lane step loop (eliminating an extra
/// `[&TreeNode; 8]` array live across the loop body and avoiding GPR register spills) and
/// specializes on `NO_NAN` to drop `is_nan()`/`default_left()` checks when the active tile is
/// verified `NaN`-free.
///
/// # Safety
/// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`], every
/// `idx[k] < nodes.len()`, `tree.n_features() <= matrix.feature_cols()` for `rows`, and whenever
/// `NO_NAN == true`, none of the feature values read from `rows` are `NaN`.
#[allow(unsafe_code)]
#[inline]
unsafe fn finish_numerical_leaf_nodes_8_from_idx_mode<
    const CMP: u8,
    const NO_NAN: bool,
    R: FastRowHandle,
>(
    nodes: &[TreeNode],
    mut idx: [usize; 8],
    rows: [R; 8],
) -> [&TreeNode; 8] {
    for _ in 0..LOCKSTEP_BURST_LEVELS {
        let ns: [&TreeNode; 8] = core::array::from_fn(|k| {
            // SAFETY: Validated `FlatTree` child indices, caller initial `idx[k]`, and leaf
            // self-loops all preserve `idx[k] < nodes.len()`.
            unsafe { nodes.get_unchecked(idx[k]) }
        });
        let all_leaf = ns[0].flags
            & ns[1].flags
            & ns[2].flags
            & ns[3].flags
            & ns[4].flags
            & ns[5].flags
            & ns[6].flags
            & ns[7].flags;
        if (all_leaf & NODE_FLAG_IS_LEAF) != 0 {
            return ns;
        }
        for k in 0..8 {
            let node = ns[k];
            // SAFETY: `FlatTree::try_new` guarantees `node.feature == 0 < 1 <= feature_cols` on
            // leaves and `node.feature < tree.n_features() <= feature_cols` on internal nodes.
            let val = unsafe { rows[k].feature_f64_unchecked(node.feature as usize) };
            let next = step_numerical_val_mode::<CMP, NO_NAN>(node, val);
            idx[k] = if node.is_leaf() { idx[k] } else { next };
        }
    }
    core::array::from_fn(|k| {
        // SAFETY: `idx[k] < nodes.len()` and validated `FlatTree` feature bounds hold for lane `k`.
        unsafe { finish_numerical_leaf_node_from_idx_unchecked::<CMP, _>(nodes, idx[k], rows[k]) }
    })
}

#[allow(unsafe_code)]
#[inline]
unsafe fn finish_numerical_leaf_nodes_8_from_idx<const CMP: u8, R: FastRowHandle>(
    nodes: &[TreeNode],
    idx: [usize; 8],
    rows: [R; 8],
) -> [&TreeNode; 8] {
    // SAFETY: Caller upholds the identical contract with `NO_NAN == false`.
    unsafe { finish_numerical_leaf_nodes_8_from_idx_mode::<CMP, false, R>(nodes, idx, rows) }
}

/// Finishes 8-row lockstep numerical traversal starting from validated node indices `idx`.
///
/// # Safety
/// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`], every
/// `idx[k] < nodes.len()`, and `tree.n_features() <= matrix.feature_cols()` for `rows`.
#[allow(unsafe_code)]
#[inline]
unsafe fn finish_numerical_8_from_idx<const CMP: u8, R: FastRowHandle>(
    nodes: &[TreeNode],
    idx: [usize; 8],
    rows: [R; 8],
) -> [f64; 8] {
    // SAFETY: Caller guarantees validated `nodes`, `idx[k] < nodes.len()`, and feature bounds.
    let leaves = unsafe { finish_numerical_leaf_nodes_8_from_idx::<CMP, _>(nodes, idx, rows) };
    leaves.map(|n| n.threshold_or_value)
}

/// Finishes 4-row lockstep numerical traversal starting from known-internal nodes `idx`
/// (stepping one level unconditionally before checking leaf flags).
///
/// # Safety
/// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`], every
/// `idx[k] < nodes.len()` with `!nodes[idx[k]].is_leaf()`, and `tree.n_features() <= matrix.feature_cols()`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn finish_numerical_leaf_nodes_4_from_internal<const CMP: u8, R: FastRowHandle>(
    nodes: &[TreeNode],
    idx: [usize; 4],
    rows: [R; 4],
) -> [&TreeNode; 4] {
    let next: [usize; 4] = core::array::from_fn(|k| {
        // SAFETY: Caller guarantees `idx[k] < nodes.len()` and `!nodes[idx[k]].is_leaf()`.
        let node = unsafe { nodes.get_unchecked(idx[k]) };
        debug_assert!(!node.is_leaf());
        // SAFETY: `FlatTree::try_new` validates `node.feature < tree.n_features() <= feature_cols`.
        let val = unsafe { rows[k].feature_f64_unchecked(node.feature as usize) };
        step_numerical_val::<CMP>(node, val)
    });
    // SAFETY: Validated `FlatTree` child indices and caller bounds hold.
    unsafe { finish_numerical_leaf_nodes_4_from_idx::<CMP, _>(nodes, next, rows) }
}

/// Finishes 4-row lockstep numerical traversal starting from known-internal nodes `idx`.
///
/// # Safety
/// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`], every
/// `idx[k] < nodes.len()` with `!nodes[idx[k]].is_leaf()`, and `tree.n_features() <= matrix.feature_cols()`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn finish_numerical_4_from_internal<const CMP: u8, R: FastRowHandle>(
    nodes: &[TreeNode],
    idx: [usize; 4],
    rows: [R; 4],
) -> [f64; 4] {
    // SAFETY: Caller guarantees validated `nodes`, internal `idx[k]`, and feature bounds.
    let leaves = unsafe { finish_numerical_leaf_nodes_4_from_internal::<CMP, _>(nodes, idx, rows) };
    leaves.map(|n| n.threshold_or_value)
}

/// Finishes 8-row lockstep numerical traversal starting from known-internal nodes `idx`
/// (stepping one level unconditionally before checking leaf flags).
///
/// # Safety
/// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`], every
/// `idx[k] < nodes.len()` with `!nodes[idx[k]].is_leaf()`, and `tree.n_features() <= matrix.feature_cols()`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn finish_numerical_leaf_nodes_8_from_internal<const CMP: u8, R: FastRowHandle>(
    nodes: &[TreeNode],
    idx: [usize; 8],
    rows: [R; 8],
) -> [&TreeNode; 8] {
    let next: [usize; 8] = core::array::from_fn(|k| {
        // SAFETY: Caller guarantees `idx[k] < nodes.len()` and `!nodes[idx[k]].is_leaf()`.
        let node = unsafe { nodes.get_unchecked(idx[k]) };
        debug_assert!(!node.is_leaf());
        // SAFETY: `FlatTree::try_new` validates `node.feature < tree.n_features() <= feature_cols`.
        let val = unsafe { rows[k].feature_f64_unchecked(node.feature as usize) };
        step_numerical_val::<CMP>(node, val)
    });
    // SAFETY: Validated `FlatTree` child indices and caller bounds hold.
    unsafe { finish_numerical_leaf_nodes_8_from_idx::<CMP, _>(nodes, next, rows) }
}

/// Finishes 8-row lockstep numerical traversal starting from known-internal nodes `idx`.
///
/// # Safety
/// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`], every
/// `idx[k] < nodes.len()` with `!nodes[idx[k]].is_leaf()`, and `tree.n_features() <= matrix.feature_cols()`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn finish_numerical_8_from_internal<const CMP: u8, R: FastRowHandle>(
    nodes: &[TreeNode],
    idx: [usize; 8],
    rows: [R; 8],
) -> [f64; 8] {
    // SAFETY: Caller guarantees validated `nodes`, internal `idx[k]`, and feature bounds.
    let leaves = unsafe { finish_numerical_leaf_nodes_8_from_internal::<CMP, _>(nodes, idx, rows) };
    leaves.map(|n| n.threshold_or_value)
}

#[allow(unsafe_code)]
#[inline(always)]
unsafe fn eval_tree_numerical_leaf_nodes_8_mode<
    const CMP: u8,
    const NO_NAN: bool,
    R: FastRowHandle,
>(
    nodes: &[TreeNode],
    rows: [R; 8],
) -> [&TreeNode; 8] {
    // SAFETY: Validated `FlatTree` always has `nodes.len() >= 1`.
    let root = unsafe { nodes.get_unchecked(0) };
    if root.is_leaf() {
        return [root; 8];
    }
    let feat0 = root.feature as usize;
    let idx: [usize; 8] = core::array::from_fn(|k| {
        // SAFETY: `FlatTree::try_new` validates `feat0 < tree.n_features() <= feature_cols`.
        let val = unsafe { rows[k].feature_f64_unchecked(feat0) };
        step_numerical_val_mode::<CMP, NO_NAN>(root, val)
    });
    // SAFETY: Validated `FlatTree` child indices and caller bounds hold.
    unsafe { finish_numerical_leaf_nodes_8_from_idx_mode::<CMP, NO_NAN, _>(nodes, idx, rows) }
}

/// Traverses a fast-numerical tree for eight validated rows simultaneously in lockstep,
/// returning terminal leaf [`TreeNode`] references.
///
/// # Safety
/// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`] and
/// `tree.n_features() <= matrix.feature_cols()` for `rows`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn eval_tree_numerical_leaf_nodes_8<const CMP: u8, R: FastRowHandle>(
    nodes: &[TreeNode],
    rows: [R; 8],
) -> [&TreeNode; 8] {
    // SAFETY: Caller guarantees validated `nodes` and feature bounds for `rows`.
    unsafe { eval_tree_numerical_leaf_nodes_8_mode::<CMP, false, _>(nodes, rows) }
}

/// Traverses a fast-numerical tree (`max_depth > 6` or small tiles) for eight validated rows
/// simultaneously in lockstep, specialized on `NO_NAN`.
///
/// # Safety
/// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`],
/// `tree.n_features() <= matrix.feature_cols()` for `rows`, and whenever `NO_NAN == true`,
/// none of the values read from `rows` are `NaN`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn eval_tree_numerical_8_mode<const CMP: u8, const NO_NAN: bool, R: FastRowHandle>(
    nodes: &[TreeNode],
    rows: [R; 8],
) -> [f64; 8] {
    // SAFETY: Caller guarantees validated `nodes`, feature bounds, and `NO_NAN` invariant.
    let leaves = unsafe { eval_tree_numerical_leaf_nodes_8_mode::<CMP, NO_NAN, _>(nodes, rows) };
    leaves.map(|n| n.threshold_or_value)
}

/// Traverses a fast-numerical tree (`max_depth > 6` or small tiles) for eight validated rows
/// simultaneously in lockstep.
///
/// # Safety
/// Caller must guarantee `nodes` comes from a validated fast-numerical [`FlatTree`] and
/// `tree.n_features() <= matrix.feature_cols()` for `rows`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn eval_tree_numerical_8<const CMP: u8, R: FastRowHandle>(
    nodes: &[TreeNode],
    rows: [R; 8],
) -> [f64; 8] {
    // SAFETY: Caller guarantees validated `nodes` and feature bounds for `rows`.
    unsafe { eval_tree_numerical_8_mode::<CMP, false, _>(nodes, rows) }
}

/// Traverses a general (numerical + optional categorical) tree for one validated row, returning
/// `Ok(leaf_node)` or `Err((feature, offending_value))` if a categorical split sees a fractional float.
#[inline]
fn eval_tree_general_leaf<R: RowHandle>(
    tree: &FlatTree,
    row: R,
) -> core::result::Result<TreeNode, (u32, f64)> {
    let nodes = tree.nodes();
    if !tree.has_extended_routing() {
        if !tree.has_categorical_splits() {
            return Ok(finish_numerical_leaf_from_idx::<NUM_CMP_LE, _>(
                nodes, 0, row,
            ));
        }
        let cat_bitsets = tree.cat_bitsets();
        let mut idx = 0usize;
        loop {
            let node = &nodes[idx];
            if node.is_leaf() {
                return Ok(*node);
            }
            let val = row.feature_f64(node.feature as usize);
            if node.is_categorical() {
                match step_categorical_val_fast(node, cat_bitsets, val) {
                    Some(next) => idx = next,
                    None => return Err((node.feature, canonicalize_f64(val))),
                }
            } else {
                idx = step_numerical_val::<NUM_CMP_LE>(node, val);
            }
        }
    }
    let cat_bitsets = tree.cat_bitsets();
    let mut idx = 0usize;
    loop {
        let node = &nodes[idx];
        if node.is_leaf() {
            return Ok(*node);
        }
        let val = row.feature_f64(node.feature as usize);
        if node.is_categorical() {
            match step_categorical_val_ext(node, cat_bitsets, val) {
                Some(next) => idx = next,
                None => return Err((node.feature, canonicalize_f64(val))),
            }
        } else {
            idx = step_numerical_val_ext(node, val);
        }
    }
}

struct RowSliceCursor<'a, T> {
    next_row: usize,
    rest: &'a mut [T],
}

/// Dispatches `f(&mut state, row_start, out_chunk)` across disjoint row-aligned mutable slices of
/// `out` (`out.len() == n_rows * stride`) using guided dynamic work claiming, zero `unsafe`, and
/// zero heap allocations for any thread count.
///
/// Guided chunk sizes start at `max_chunk_rows` (amortizing per-tree [`FlatArrayTree`] builds over
/// L2-sized stripes) and taper smoothly down to `min_chunk_rows` (multiple of [`INFER_ROW_TILE`]
/// = 64 rows, eliminating both false sharing on `out` and P-core / E-core barrier tail skew). Each
/// worker initializes `state` via `init()` once and reuses it across every chunk it claims.
#[allow(clippy::too_many_arguments)]
fn parallel_for_each_row_slice_with<T: Send, S, Init, F>(
    pool: Option<&ThreadPool>,
    n_rows: usize,
    stride: usize,
    min_grain: usize,
    max_chunk_rows: usize,
    out: &mut [T],
    init: Init,
    f: F,
) where
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut [T]) + Sync,
{
    debug_assert_eq!(out.len(), n_rows * stride);
    if n_rows == 0 || stride == 0 {
        return;
    }
    let max_parts = n_rows.div_ceil(min_grain.max(1));
    let Some(pool) = pool.filter(|p| p.num_threads() > 1 && max_parts > 1) else {
        let mut state = init();
        f(&mut state, 0, out);
        return;
    };
    let active_threads = pool.num_threads().min(max_parts);
    let max_step = max_chunk_rows.max(INFER_ROW_TILE);
    let min_step = PARALLEL_DYNAMIC_MIN_CHUNK
        .min(max_step)
        .max(INFER_ROW_TILE.min(max_step));

    let cursor = Mutex::new(RowSliceCursor {
        next_row: 0,
        rest: out,
    });

    pool.broadcast_up_to(active_threads, |_tid, _| {
        let mut state = init();
        loop {
            let claimed = {
                let mut guard = cursor.lock().unwrap_or_else(|e| e.into_inner());
                let remaining = guard.rest.len() / stride;
                if remaining == 0 {
                    None
                } else {
                    let guided = remaining / (active_threads * 2);
                    let mut take = guided.clamp(min_step, max_step).min(remaining);
                    if take < remaining && take >= INFER_ROW_TILE {
                        take &= !(INFER_ROW_TILE - 1);
                    }
                    let start_row = guard.next_row;
                    let rest = core::mem::take(&mut guard.rest);
                    let (head, tail) = rest.split_at_mut(take * stride);
                    guard.rest = tail;
                    guard.next_row = start_row + take;
                    Some((start_row, head))
                }
            };
            let Some((start_row, chunk)) = claimed else {
                break;
            };
            f(&mut state, start_row, chunk);
        }
    });
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn parallel_for_each_row_out_with<S, Init, F>(
    pool: Option<&ThreadPool>,
    n_rows: usize,
    stride: usize,
    min_grain: usize,
    max_chunk_rows: usize,
    out: &mut [f64],
    init: Init,
    f: F,
) where
    Init: Fn() -> S + Sync,
    F: Fn(&mut S, usize, &mut [f64]) + Sync,
{
    parallel_for_each_row_slice_with(
        pool,
        n_rows,
        stride,
        min_grain,
        max_chunk_rows,
        out,
        init,
        f,
    );
}

/// Evaluates one compile-time depth `D` [`FlatArrayTree`] across a scalar (`num_outputs == 1`)
/// output tile using explicitly unrolled 8-row, 4-row, and 1-row traversal.
///
/// # Safety
/// Caller must guarantee `row_start + tile_out.len() <= matrix.n_rows()` and every materialized
/// slot feature in `arr.internal[1..(1<<D)]` is `< matrix.feature_cols()`.
#[allow(unsafe_code)]
#[inline(never)]
unsafe fn eval_array_tree_tile_scalar_const<const D: usize, const MODE: u8, M: MatrixRows>(
    arr: &FlatArrayTree,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
) {
    let tile_rows = tile_out.len();
    let mut lr = 0usize;
    while lr + 8 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 8 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows8(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let vals = unsafe { eval_array_tree_8_const::<D, MODE, _>(arr, rows) };
        for (dst, val) in tile_out[lr..lr + 8].iter_mut().zip(vals) {
            *dst += val;
        }
        lr += 8;
    }
    if lr + 4 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 4 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows4(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let vals = unsafe { eval_array_tree_4_const::<D, MODE, _>(arr, rows) };
        for (dst, val) in tile_out[lr..lr + 4].iter_mut().zip(vals) {
            *dst += val;
        }
        lr += 4;
    }
    while lr < tile_rows {
        // SAFETY: Caller guarantees `row_start + lr < matrix.n_rows()`.
        let row = unsafe { matrix.fast_row(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        tile_out[lr] += unsafe { eval_array_tree_1_const::<D, MODE, _>(arr, row) };
        lr += 1;
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) use avx2_array_f32::{
    COMPACT_DEEP_MAX_NODES, COMPACT_FLAG_IS_LEAF, CompactNodeF32, build_compact_leaf_id_nodes,
    build_compact_nodes, compact_deep_min_rows, finish_f32_1_leaf_node_from_internal_mode,
    finish_f32_4_leaf_nodes_rows_mode, finish_f32_8_leaf_nodes_rows_mode,
    finish_f32_16_leaf_nodes_rows_mode, step_compact_f32,
};

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod avx2_array_f32 {
    use super::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_aligned_f32x8(chunk: &[f32; 8]) -> __m256 {
        let ptr = core::ptr::from_ref(chunk).cast::<f32>();
        debug_assert!(ptr.addr().is_multiple_of(32));
        // SAFETY: `chunk` is a 32-byte aligned slice element inside `#[repr(C, align(32))]`
        // `FlatArrayTreeF32::thresholds` with full 32-byte provenance.
        unsafe { _mm256_load_ps(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn load_aligned_u32x8(chunk: &[u32; 8]) -> __m256i {
        let ptr = core::ptr::from_ref(chunk).cast::<__m256i>();
        debug_assert!(ptr.addr().is_multiple_of(32));
        // SAFETY: `chunk` is a 32-byte aligned slice element inside `#[repr(C, align(32))]`
        // `FlatArrayTreeF32::{features, def_right_mask}` with full 32-byte provenance.
        unsafe { _mm256_load_si256(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn gather_f32(base: *const f32, indices: __m256i) -> __m256 {
        // SAFETY: Caller guarantees every `i32` lane in `indices` is non-negative and within
        // the live `&[f32]` slice from which `base` was derived.
        unsafe { _mm256_i32gather_ps::<4>(base, indices) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn gather_u32(base: *const i32, indices: __m256i) -> __m256i {
        // SAFETY: Caller guarantees every `i32` lane in `indices` is in `0..64` within the
        // live `[u32; 64]` slice from which `base` was derived.
        unsafe { _mm256_i32gather_epi32::<4>(base, indices) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn gather_f64x4(base: *const f64, indices: __m128i) -> __m256d {
        // SAFETY: Caller guarantees every `i32` lane in `indices` is in `0..64` within the
        // live `[f64; 64]` leaves array from which `base` was derived.
        unsafe { _mm256_i32gather_pd::<8>(base, indices) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn add_store_f64x4(dst: &mut [f64; 4], vals: __m256d) {
        let ptr = core::ptr::from_mut(dst).cast::<f64>();
        // SAFETY: `dst` is a live exclusive reference to `[f64; 4]` (32 bytes, full provenance).
        let cur = unsafe { _mm256_loadu_pd(ptr) };
        let sum = _mm256_add_pd(cur, vals);
        // SAFETY: `dst` is a live exclusive reference to `[f64; 4]` (32 bytes, full provenance).
        unsafe { _mm256_storeu_pd(ptr, sum) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn store_u32x8(dst: &mut [u32; 8], v: __m256i) {
        let ptr = core::ptr::from_mut(dst).cast::<__m256i>();
        // SAFETY: `dst` is a live exclusive reference to `[u32; 8]` (32 bytes, full provenance).
        unsafe { _mm256_storeu_si256(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn cmp_go_right<const MIXED_DEF: bool>(vals: __m256, thresh: __m256, dr: __m256) -> __m256i {
        let gt = _mm256_cmp_ps::<_CMP_GT_OQ>(vals, thresh);
        let mask = if MIXED_DEF {
            let unord = _mm256_cmp_ps::<_CMP_UNORD_Q>(vals, thresh);
            _mm256_or_ps(gt, _mm256_and_ps(unord, dr))
        } else {
            gt
        };
        _mm256_castps_si256(mask)
    }

    /// Evaluates two 8-row blocks (16 rows total) across levels `0..D` with low YMM register
    /// pressure (loading level tables from L1d-resident `arr` on demand instead of hoisting all
    /// levels into YMM registers, keeping `idx_a` and `idx_b` genuinely interleaved in flight).
    ///
    /// # Safety
    /// Caller must guarantee `base_a` and `base_b` each derive from a live `&[f32]` covering at
    /// least `8 * n_cols` elements, `8 * n_cols <= i32::MAX as usize`, and every
    /// `arr.features[1..(1 << D)] < n_cols`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn eval_16_leaves<const D: usize, const MIXED_DEF: bool>(
        arr: &FlatArrayTreeF32,
        base_a: *const f32,
        base_b: *const f32,
        row_offsets: __m256i,
        elem0: __m256i,
    ) -> (__m256i, __m256i) {
        let two = _mm256_set1_epi32(2);
        let t0 = _mm256_set1_ps(arr.thresholds[1]);
        let dr0 = _mm256_castsi256_ps(_mm256_set1_epi32(arr.def_right_mask[1] as i32));
        // SAFETY: `elem0[k] = row_offsets[k] + arr.features[1] < 8 * n_cols`, inside `base_a`.
        let va0 = unsafe { gather_f32(base_a, elem0) };
        // SAFETY: `elem0[k] < 8 * n_cols`, inside `base_b`.
        let vb0 = unsafe { gather_f32(base_b, elem0) };
        let mut idx_a = _mm256_sub_epi32(two, cmp_go_right::<MIXED_DEF>(va0, t0, dr0));
        let mut idx_b = _mm256_sub_epi32(two, cmp_go_right::<MIXED_DEF>(vb0, t0, dr0));

        if D >= 2 {
            let f_0_7 = load_aligned_u32x8(arr.features[0..8].try_into().unwrap());
            let t_0_7 = load_aligned_f32x8(arr.thresholds[0..8].try_into().unwrap());
            let fa = _mm256_permutevar8x32_epi32(f_0_7, idx_a);
            let fb = _mm256_permutevar8x32_epi32(f_0_7, idx_b);
            let ia = _mm256_add_epi32(row_offsets, fa);
            let ib = _mm256_add_epi32(row_offsets, fb);
            // SAFETY: `idx_a in 2..4`, `fa < n_cols`, so `ia[k] < 8 * n_cols`.
            let va = unsafe { gather_f32(base_a, ia) };
            // SAFETY: `idx_b in 2..4`, `fb < n_cols`, so `ib[k] < 8 * n_cols`.
            let vb = unsafe { gather_f32(base_b, ib) };
            let ta = _mm256_permutevar8x32_ps(t_0_7, idx_a);
            let tb = _mm256_permutevar8x32_ps(t_0_7, idx_b);
            let (dra, drb) = if MIXED_DEF {
                let dr_0_7 = load_aligned_u32x8(arr.def_right_mask[0..8].try_into().unwrap());
                (
                    _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(dr_0_7, idx_a)),
                    _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(dr_0_7, idx_b)),
                )
            } else {
                (dr0, dr0)
            };
            idx_a = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_a),
                cmp_go_right::<MIXED_DEF>(va, ta, dra),
            );
            idx_b = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_b),
                cmp_go_right::<MIXED_DEF>(vb, tb, drb),
            );
        }

        if D >= 3 {
            let f_0_7 = load_aligned_u32x8(arr.features[0..8].try_into().unwrap());
            let t_0_7 = load_aligned_f32x8(arr.thresholds[0..8].try_into().unwrap());
            let fa = _mm256_permutevar8x32_epi32(f_0_7, idx_a);
            let fb = _mm256_permutevar8x32_epi32(f_0_7, idx_b);
            let ia = _mm256_add_epi32(row_offsets, fa);
            let ib = _mm256_add_epi32(row_offsets, fb);
            // SAFETY: `idx_a in 4..8`, `fa < n_cols`, so `ia[k] < 8 * n_cols`.
            let va = unsafe { gather_f32(base_a, ia) };
            // SAFETY: `idx_b in 4..8`, `fb < n_cols`, so `ib[k] < 8 * n_cols`.
            let vb = unsafe { gather_f32(base_b, ib) };
            let ta = _mm256_permutevar8x32_ps(t_0_7, idx_a);
            let tb = _mm256_permutevar8x32_ps(t_0_7, idx_b);
            let (dra, drb) = if MIXED_DEF {
                let dr_0_7 = load_aligned_u32x8(arr.def_right_mask[0..8].try_into().unwrap());
                (
                    _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(dr_0_7, idx_a)),
                    _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(dr_0_7, idx_b)),
                )
            } else {
                (dr0, dr0)
            };
            idx_a = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_a),
                cmp_go_right::<MIXED_DEF>(va, ta, dra),
            );
            idx_b = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_b),
                cmp_go_right::<MIXED_DEF>(vb, tb, drb),
            );
        }

        if D >= 4 {
            let f_8_15 = load_aligned_u32x8(arr.features[8..16].try_into().unwrap());
            let t_8_15 = load_aligned_f32x8(arr.thresholds[8..16].try_into().unwrap());
            let fa = _mm256_permutevar8x32_epi32(f_8_15, idx_a);
            let fb = _mm256_permutevar8x32_epi32(f_8_15, idx_b);
            let ia = _mm256_add_epi32(row_offsets, fa);
            let ib = _mm256_add_epi32(row_offsets, fb);
            // SAFETY: `idx_a in 8..16` (low 3 bits select `0..8` of `f_8_15`), `fa < n_cols`.
            let va = unsafe { gather_f32(base_a, ia) };
            // SAFETY: `idx_b in 8..16`, `fb < n_cols`.
            let vb = unsafe { gather_f32(base_b, ib) };
            let ta = _mm256_permutevar8x32_ps(t_8_15, idx_a);
            let tb = _mm256_permutevar8x32_ps(t_8_15, idx_b);
            let (dra, drb) = if MIXED_DEF {
                let dr_8_15 = load_aligned_u32x8(arr.def_right_mask[8..16].try_into().unwrap());
                (
                    _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(dr_8_15, idx_a)),
                    _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(dr_8_15, idx_b)),
                )
            } else {
                (dr0, dr0)
            };
            idx_a = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_a),
                cmp_go_right::<MIXED_DEF>(va, ta, dra),
            );
            idx_b = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_b),
                cmp_go_right::<MIXED_DEF>(vb, tb, drb),
            );
        }

        if D >= 5 {
            let f_16_23 = load_aligned_u32x8(arr.features[16..24].try_into().unwrap());
            let f_24_31 = load_aligned_u32x8(arr.features[24..32].try_into().unwrap());
            let sel_a = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(idx_a));
            let sel_b = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(idx_b));
            let fa = _mm256_castps_si256(_mm256_blendv_ps(
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(f_16_23, idx_a)),
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(f_24_31, idx_a)),
                sel_a,
            ));
            let fb = _mm256_castps_si256(_mm256_blendv_ps(
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(f_16_23, idx_b)),
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(f_24_31, idx_b)),
                sel_b,
            ));
            let ia = _mm256_add_epi32(row_offsets, fa);
            let ib = _mm256_add_epi32(row_offsets, fb);
            // SAFETY: `idx_a in 16..32`, `fa < n_cols`, so `ia[k] < 8 * n_cols`.
            let va = unsafe { gather_f32(base_a, ia) };
            // SAFETY: `idx_b in 16..32`, `fb < n_cols`, so `ib[k] < 8 * n_cols`.
            let vb = unsafe { gather_f32(base_b, ib) };
            let t_16_23 = load_aligned_f32x8(arr.thresholds[16..24].try_into().unwrap());
            let t_24_31 = load_aligned_f32x8(arr.thresholds[24..32].try_into().unwrap());
            let ta = _mm256_blendv_ps(
                _mm256_permutevar8x32_ps(t_16_23, idx_a),
                _mm256_permutevar8x32_ps(t_24_31, idx_a),
                sel_a,
            );
            let tb = _mm256_blendv_ps(
                _mm256_permutevar8x32_ps(t_16_23, idx_b),
                _mm256_permutevar8x32_ps(t_24_31, idx_b),
                sel_b,
            );
            let (dra, drb) = if MIXED_DEF {
                let dr_16_23 = load_aligned_u32x8(arr.def_right_mask[16..24].try_into().unwrap());
                let dr_24_31 = load_aligned_u32x8(arr.def_right_mask[24..32].try_into().unwrap());
                (
                    _mm256_blendv_ps(
                        _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(dr_16_23, idx_a)),
                        _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(dr_24_31, idx_a)),
                        sel_a,
                    ),
                    _mm256_blendv_ps(
                        _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(dr_16_23, idx_b)),
                        _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(dr_24_31, idx_b)),
                        sel_b,
                    ),
                )
            } else {
                (dr0, dr0)
            };
            idx_a = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_a),
                cmp_go_right::<MIXED_DEF>(va, ta, dra),
            );
            idx_b = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_b),
                cmp_go_right::<MIXED_DEF>(vb, tb, drb),
            );
        }

        if D >= 6 {
            let f_32_39 = load_aligned_u32x8(arr.features[32..40].try_into().unwrap());
            let f_40_47 = load_aligned_u32x8(arr.features[40..48].try_into().unwrap());
            let f_48_55 = load_aligned_u32x8(arr.features[48..56].try_into().unwrap());
            let f_56_63 = load_aligned_u32x8(arr.features[56..64].try_into().unwrap());
            let sel_lo_a = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(idx_a));
            let sel_hi_a = _mm256_castsi256_ps(_mm256_slli_epi32::<27>(idx_a));
            let sel_lo_b = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(idx_b));
            let sel_hi_b = _mm256_castsi256_ps(_mm256_slli_epi32::<27>(idx_b));
            let fa_lo = _mm256_blendv_ps(
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(f_32_39, idx_a)),
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(f_40_47, idx_a)),
                sel_lo_a,
            );
            let fa_hi = _mm256_blendv_ps(
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(f_48_55, idx_a)),
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(f_56_63, idx_a)),
                sel_lo_a,
            );
            let fa = _mm256_castps_si256(_mm256_blendv_ps(fa_lo, fa_hi, sel_hi_a));
            let fb_lo = _mm256_blendv_ps(
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(f_32_39, idx_b)),
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(f_40_47, idx_b)),
                sel_lo_b,
            );
            let fb_hi = _mm256_blendv_ps(
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(f_48_55, idx_b)),
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(f_56_63, idx_b)),
                sel_lo_b,
            );
            let fb = _mm256_castps_si256(_mm256_blendv_ps(fb_lo, fb_hi, sel_hi_b));
            let ia = _mm256_add_epi32(row_offsets, fa);
            let ib = _mm256_add_epi32(row_offsets, fb);
            // SAFETY: `idx_a in 32..64`, `fa < n_cols`, so `ia[k] < 8 * n_cols`.
            let va = unsafe { gather_f32(base_a, ia) };
            // SAFETY: `idx_b in 32..64`, `fb < n_cols`, so `ib[k] < 8 * n_cols`.
            let vb = unsafe { gather_f32(base_b, ib) };
            let t_32_39 = load_aligned_f32x8(arr.thresholds[32..40].try_into().unwrap());
            let t_40_47 = load_aligned_f32x8(arr.thresholds[40..48].try_into().unwrap());
            let t_48_55 = load_aligned_f32x8(arr.thresholds[48..56].try_into().unwrap());
            let t_56_63 = load_aligned_f32x8(arr.thresholds[56..64].try_into().unwrap());
            let ta_lo = _mm256_blendv_ps(
                _mm256_permutevar8x32_ps(t_32_39, idx_a),
                _mm256_permutevar8x32_ps(t_40_47, idx_a),
                sel_lo_a,
            );
            let ta_hi = _mm256_blendv_ps(
                _mm256_permutevar8x32_ps(t_48_55, idx_a),
                _mm256_permutevar8x32_ps(t_56_63, idx_a),
                sel_lo_a,
            );
            let ta = _mm256_blendv_ps(ta_lo, ta_hi, sel_hi_a);
            let tb_lo = _mm256_blendv_ps(
                _mm256_permutevar8x32_ps(t_32_39, idx_b),
                _mm256_permutevar8x32_ps(t_40_47, idx_b),
                sel_lo_b,
            );
            let tb_hi = _mm256_blendv_ps(
                _mm256_permutevar8x32_ps(t_48_55, idx_b),
                _mm256_permutevar8x32_ps(t_56_63, idx_b),
                sel_lo_b,
            );
            let tb = _mm256_blendv_ps(tb_lo, tb_hi, sel_hi_b);
            let (dra, drb) = if MIXED_DEF {
                let dr_ptr = arr.def_right_mask.as_ptr().cast::<i32>();
                // SAFETY: `idx_a in 32..64 < 64 == arr.def_right_mask.len()`.
                let a = _mm256_castsi256_ps(unsafe { gather_u32(dr_ptr, idx_a) });
                // SAFETY: `idx_b in 32..64 < 64 == arr.def_right_mask.len()`.
                let b = _mm256_castsi256_ps(unsafe { gather_u32(dr_ptr, idx_b) });
                (a, b)
            } else {
                (dr0, dr0)
            };
            idx_a = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_a),
                cmp_go_right::<MIXED_DEF>(va, ta, dra),
            );
            idx_b = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx_b),
                cmp_go_right::<MIXED_DEF>(vb, tb, drb),
            );
        }

        let mask = _mm256_set1_epi32(((1usize << D) - 1) as i32);
        (_mm256_and_si256(idx_a, mask), _mm256_and_si256(idx_b, mask))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn eval_8_leaves<const D: usize, const MIXED_DEF: bool>(
        arr: &FlatArrayTreeF32,
        base: *const f32,
        row_offsets: __m256i,
        elem0: __m256i,
    ) -> __m256i {
        let two = _mm256_set1_epi32(2);
        let t0 = _mm256_set1_ps(arr.thresholds[1]);
        let dr0 = _mm256_castsi256_ps(_mm256_set1_epi32(arr.def_right_mask[1] as i32));
        // SAFETY: `elem0[k] < 8 * n_cols`, strictly inside `base`.
        let v0 = unsafe { gather_f32(base, elem0) };
        let mut idx = _mm256_sub_epi32(two, cmp_go_right::<MIXED_DEF>(v0, t0, dr0));

        if D >= 2 {
            let f_0_7 = load_aligned_u32x8(arr.features[0..8].try_into().unwrap());
            let t_0_7 = load_aligned_f32x8(arr.thresholds[0..8].try_into().unwrap());
            let f = _mm256_permutevar8x32_epi32(f_0_7, idx);
            let i = _mm256_add_epi32(row_offsets, f);
            // SAFETY: `idx in 2..4`, `f < n_cols`, so `i[k] < 8 * n_cols`.
            let v = unsafe { gather_f32(base, i) };
            let t = _mm256_permutevar8x32_ps(t_0_7, idx);
            let dr = if MIXED_DEF {
                let dr_0_7 = load_aligned_u32x8(arr.def_right_mask[0..8].try_into().unwrap());
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(dr_0_7, idx))
            } else {
                dr0
            };
            idx = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx),
                cmp_go_right::<MIXED_DEF>(v, t, dr),
            );
        }
        if D >= 3 {
            let f_0_7 = load_aligned_u32x8(arr.features[0..8].try_into().unwrap());
            let t_0_7 = load_aligned_f32x8(arr.thresholds[0..8].try_into().unwrap());
            let f = _mm256_permutevar8x32_epi32(f_0_7, idx);
            let i = _mm256_add_epi32(row_offsets, f);
            // SAFETY: `idx in 4..8`, `f < n_cols`, so `i[k] < 8 * n_cols`.
            let v = unsafe { gather_f32(base, i) };
            let t = _mm256_permutevar8x32_ps(t_0_7, idx);
            let dr = if MIXED_DEF {
                let dr_0_7 = load_aligned_u32x8(arr.def_right_mask[0..8].try_into().unwrap());
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(dr_0_7, idx))
            } else {
                dr0
            };
            idx = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx),
                cmp_go_right::<MIXED_DEF>(v, t, dr),
            );
        }
        if D >= 4 {
            let f_8_15 = load_aligned_u32x8(arr.features[8..16].try_into().unwrap());
            let t_8_15 = load_aligned_f32x8(arr.thresholds[8..16].try_into().unwrap());
            let f = _mm256_permutevar8x32_epi32(f_8_15, idx);
            let i = _mm256_add_epi32(row_offsets, f);
            // SAFETY: `idx in 8..16`, `f < n_cols`, so `i[k] < 8 * n_cols`.
            let v = unsafe { gather_f32(base, i) };
            let t = _mm256_permutevar8x32_ps(t_8_15, idx);
            let dr = if MIXED_DEF {
                let dr_8_15 = load_aligned_u32x8(arr.def_right_mask[8..16].try_into().unwrap());
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(dr_8_15, idx))
            } else {
                dr0
            };
            idx = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx),
                cmp_go_right::<MIXED_DEF>(v, t, dr),
            );
        }
        if D >= 5 {
            let f_16_23 = load_aligned_u32x8(arr.features[16..24].try_into().unwrap());
            let f_24_31 = load_aligned_u32x8(arr.features[24..32].try_into().unwrap());
            let sel = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(idx));
            let f = _mm256_castps_si256(_mm256_blendv_ps(
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(f_16_23, idx)),
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(f_24_31, idx)),
                sel,
            ));
            let i = _mm256_add_epi32(row_offsets, f);
            // SAFETY: `idx in 16..32`, `f < n_cols`, so `i[k] < 8 * n_cols`.
            let v = unsafe { gather_f32(base, i) };
            let t_16_23 = load_aligned_f32x8(arr.thresholds[16..24].try_into().unwrap());
            let t_24_31 = load_aligned_f32x8(arr.thresholds[24..32].try_into().unwrap());
            let t = _mm256_blendv_ps(
                _mm256_permutevar8x32_ps(t_16_23, idx),
                _mm256_permutevar8x32_ps(t_24_31, idx),
                sel,
            );
            let dr = if MIXED_DEF {
                let dr_16_23 = load_aligned_u32x8(arr.def_right_mask[16..24].try_into().unwrap());
                let dr_24_31 = load_aligned_u32x8(arr.def_right_mask[24..32].try_into().unwrap());
                _mm256_blendv_ps(
                    _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(dr_16_23, idx)),
                    _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(dr_24_31, idx)),
                    sel,
                )
            } else {
                dr0
            };
            idx = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx),
                cmp_go_right::<MIXED_DEF>(v, t, dr),
            );
        }
        if D >= 6 {
            let f_32_39 = load_aligned_u32x8(arr.features[32..40].try_into().unwrap());
            let f_40_47 = load_aligned_u32x8(arr.features[40..48].try_into().unwrap());
            let f_48_55 = load_aligned_u32x8(arr.features[48..56].try_into().unwrap());
            let f_56_63 = load_aligned_u32x8(arr.features[56..64].try_into().unwrap());
            let sel_lo = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(idx));
            let sel_hi = _mm256_castsi256_ps(_mm256_slli_epi32::<27>(idx));
            let f_lo = _mm256_blendv_ps(
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(f_32_39, idx)),
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(f_40_47, idx)),
                sel_lo,
            );
            let f_hi = _mm256_blendv_ps(
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(f_48_55, idx)),
                _mm256_castsi256_ps(_mm256_permutevar8x32_epi32(f_56_63, idx)),
                sel_lo,
            );
            let f = _mm256_castps_si256(_mm256_blendv_ps(f_lo, f_hi, sel_hi));
            let i = _mm256_add_epi32(row_offsets, f);
            // SAFETY: `idx in 32..64`, `f < n_cols`, so `i[k] < 8 * n_cols`.
            let v = unsafe { gather_f32(base, i) };
            let t_32_39 = load_aligned_f32x8(arr.thresholds[32..40].try_into().unwrap());
            let t_40_47 = load_aligned_f32x8(arr.thresholds[40..48].try_into().unwrap());
            let t_48_55 = load_aligned_f32x8(arr.thresholds[48..56].try_into().unwrap());
            let t_56_63 = load_aligned_f32x8(arr.thresholds[56..64].try_into().unwrap());
            let t_lo = _mm256_blendv_ps(
                _mm256_permutevar8x32_ps(t_32_39, idx),
                _mm256_permutevar8x32_ps(t_40_47, idx),
                sel_lo,
            );
            let t_hi = _mm256_blendv_ps(
                _mm256_permutevar8x32_ps(t_48_55, idx),
                _mm256_permutevar8x32_ps(t_56_63, idx),
                sel_lo,
            );
            let t = _mm256_blendv_ps(t_lo, t_hi, sel_hi);
            let dr = if MIXED_DEF {
                let dr_ptr = arr.def_right_mask.as_ptr().cast::<i32>();
                // SAFETY: `idx in 32..64 < 64 == arr.def_right_mask.len()`.
                _mm256_castsi256_ps(unsafe { gather_u32(dr_ptr, idx) })
            } else {
                dr0
            };
            idx = _mm256_sub_epi32(
                _mm256_slli_epi32::<1>(idx),
                cmp_go_right::<MIXED_DEF>(v, t, dr),
            );
        }

        let mask = _mm256_set1_epi32(((1usize << D) - 1) as i32);
        _mm256_and_si256(idx, mask)
    }

    #[inline(always)]
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    unsafe fn eval_1_scalar<const D: usize, const MIXED_DEF: bool>(
        arr: &FlatArrayTreeF32,
        row: &[f32],
    ) -> f64 {
        let mut idx = 1usize;
        for _ in 0..D {
            debug_assert!(idx < ARRAY_TREE_INTERNAL_SLOTS);
            // SAFETY: `idx < 64` at every level `0..D` (`D <= 6`).
            let feat = unsafe { *arr.features.get_unchecked(idx) } as usize;
            // SAFETY: `idx < 64`.
            let thresh = unsafe { *arr.thresholds.get_unchecked(idx) };
            // SAFETY: Caller guarantees every materialized `feat < row.len()`.
            let val = unsafe { *row.get_unchecked(feat) };
            let go_right = if MIXED_DEF {
                // SAFETY: `idx < 64`.
                let dr = unsafe { *arr.def_right_mask.get_unchecked(idx) } != 0;
                if dr { !(val <= thresh) } else { val > thresh }
            } else {
                val > thresh
            };
            idx = (idx << 1) | usize::from(go_right);
        }
        let leaf_mask = (1usize << D) - 1;
        // SAFETY: `leaf_mask < 64 == arr.leaves.len()`.
        unsafe { *arr.leaves.get_unchecked(idx & leaf_mask) }
    }

    /// Evaluates one compile-time depth `D` [`FlatArrayTreeF32`] across a scalar (`K = 1`)
    /// row-major `f32` tile via 16-row (2×8) AVX2 SIMD, 8-row AVX2 cleanup, and 1-row scalar tail.
    ///
    /// # Safety
    /// Caller must guarantee AVX2 is supported on the current CPU,
    /// `(row_start + tile_out.len()) * n_cols <= data.len()`, `8 * n_cols <= i32::MAX as usize`,
    /// and every materialized `arr.features[1..(1 << D)] < n_cols`.
    #[target_feature(enable = "avx2")]
    #[inline(never)]
    pub(super) unsafe fn eval_tile_scalar<const D: usize, const MIXED_DEF: bool>(
        arr: &FlatArrayTreeF32,
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
    ) {
        let tile_rows = tile_out.len();
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let tile_ptr = tile_data.as_ptr();
        let stride8 = 8 * n_cols;
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));
        let leaves_ptr = arr.leaves.as_ptr();

        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr + 16 <= tile_rows {
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`, preserving `tile_data` provenance.
            let base_a = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `row_off + 8 * n_cols + 8 * n_cols <= tile_data.len()`.
            let base_b = unsafe { tile_ptr.add(row_off + stride8) };
            // SAFETY: `base_a` and `base_b` each cover `8 * n_cols <= i32::MAX` elements inside
            // `tile_data`, and caller guarantees every `arr.features[1..(1 << D)] < n_cols`.
            let (la, lb) =
                unsafe { eval_16_leaves::<D, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) };
            let la_lo = _mm256_castsi256_si128(la);
            let la_hi = _mm256_extracti128_si256::<1>(la);
            let lb_lo = _mm256_castsi256_si128(lb);
            let lb_hi = _mm256_extracti128_si256::<1>(lb);
            // SAFETY: Every lane in `la_lo` is masked to `0..(1 << D) <= 64`.
            let va_lo = unsafe { gather_f64x4(leaves_ptr, la_lo) };
            // SAFETY: Every lane in `la_hi` is masked to `0..(1 << D) <= 64`.
            let va_hi = unsafe { gather_f64x4(leaves_ptr, la_hi) };
            // SAFETY: Every lane in `lb_lo` is masked to `0..(1 << D) <= 64`.
            let vb_lo = unsafe { gather_f64x4(leaves_ptr, lb_lo) };
            // SAFETY: Every lane in `lb_hi` is masked to `0..(1 << D) <= 64`.
            let vb_hi = unsafe { gather_f64x4(leaves_ptr, lb_hi) };
            let out_chunk = &mut tile_out[lr..lr + 16];
            add_store_f64x4((&mut out_chunk[0..4]).try_into().unwrap(), va_lo);
            add_store_f64x4((&mut out_chunk[4..8]).try_into().unwrap(), va_hi);
            add_store_f64x4((&mut out_chunk[8..12]).try_into().unwrap(), vb_lo);
            add_store_f64x4((&mut out_chunk[12..16]).try_into().unwrap(), vb_hi);
            lr += 16;
            row_off += 16 * n_cols;
        }
        if lr + 8 <= tile_rows {
            // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
            let base = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `base` covers `8 * n_cols <= i32::MAX` elements and feature bounds hold.
            let leaves_idx =
                unsafe { eval_8_leaves::<D, MIXED_DEF>(arr, base, row_offsets, elem0) };
            let l_lo = _mm256_castsi256_si128(leaves_idx);
            let l_hi = _mm256_extracti128_si256::<1>(leaves_idx);
            // SAFETY: Every lane in `l_lo` is masked to `0..(1 << D) <= 64`.
            let v_lo = unsafe { gather_f64x4(leaves_ptr, l_lo) };
            // SAFETY: Every lane in `l_hi` is masked to `0..(1 << D) <= 64`.
            let v_hi = unsafe { gather_f64x4(leaves_ptr, l_hi) };
            let out_chunk = &mut tile_out[lr..lr + 8];
            add_store_f64x4((&mut out_chunk[0..4]).try_into().unwrap(), v_lo);
            add_store_f64x4((&mut out_chunk[4..8]).try_into().unwrap(), v_hi);
            lr += 8;
            row_off += stride8;
        }
        while lr < tile_rows {
            let row = &tile_data[row_off..row_off + n_cols];
            // SAFETY: Caller guarantees every materialized `arr.features[1..(1 << D)] < n_cols`.
            tile_out[lr] += unsafe { eval_1_scalar::<D, MIXED_DEF>(arr, row) };
            lr += 1;
            row_off += n_cols;
        }
    }

    /// Evaluates one compile-time depth `D` [`FlatArrayTreeF32`] into output channel `out_idx` of
    /// a multi-output (`K > 1`) row-major `f32` tile via 16-row / 8-row AVX2 SIMD plus 1-row tail.
    ///
    /// # Safety
    /// Caller must guarantee AVX2 is supported,
    /// `(row_start + tile_out.len() / num_outputs) * n_cols <= data.len()`,
    /// `8 * n_cols <= i32::MAX as usize`, `out_idx < num_outputs`, and every materialized
    /// `arr.features[1..(1 << D)] < n_cols`.
    #[target_feature(enable = "avx2")]
    #[inline(never)]
    pub(super) unsafe fn eval_tile_multi<const D: usize, const MIXED_DEF: bool>(
        arr: &FlatArrayTreeF32,
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
        out_idx: usize,
    ) {
        let tile_rows = tile_out.len() / num_outputs;
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let tile_ptr = tile_data.as_ptr();
        let stride8 = 8 * n_cols;
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));

        let mut idxs_a = [0u32; 8];
        let mut idxs_b = [0u32; 8];
        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr + 16 <= tile_rows {
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_a = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_b = unsafe { tile_ptr.add(row_off + stride8) };
            // SAFETY: `base_a` and `base_b` each cover `8 * n_cols <= i32::MAX` elements and
            // feature bounds hold.
            let (la, lb) =
                unsafe { eval_16_leaves::<D, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) };
            store_u32x8(&mut idxs_a, la);
            store_u32x8(&mut idxs_b, lb);
            for (row_out, &slot) in tile_out[lr * num_outputs..(lr + 8) * num_outputs]
                .chunks_exact_mut(num_outputs)
                .zip(&idxs_a)
            {
                row_out[out_idx] += arr.leaves[slot as usize];
            }
            for (row_out, &slot) in tile_out[(lr + 8) * num_outputs..(lr + 16) * num_outputs]
                .chunks_exact_mut(num_outputs)
                .zip(&idxs_b)
            {
                row_out[out_idx] += arr.leaves[slot as usize];
            }
            lr += 16;
            row_off += 16 * n_cols;
        }
        if lr + 8 <= tile_rows {
            // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
            let base = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `base` covers `8 * n_cols <= i32::MAX` elements and feature bounds hold.
            let la = unsafe { eval_8_leaves::<D, MIXED_DEF>(arr, base, row_offsets, elem0) };
            store_u32x8(&mut idxs_a, la);
            for (row_out, &slot) in tile_out[lr * num_outputs..(lr + 8) * num_outputs]
                .chunks_exact_mut(num_outputs)
                .zip(&idxs_a)
            {
                row_out[out_idx] += arr.leaves[slot as usize];
            }
            lr += 8;
            row_off += stride8;
        }
        while lr < tile_rows {
            let row = &tile_data[row_off..row_off + n_cols];
            // SAFETY: Caller guarantees every materialized `arr.features[1..(1 << D)] < n_cols`.
            tile_out[lr * num_outputs + out_idx] +=
                unsafe { eval_1_scalar::<D, MIXED_DEF>(arr, row) };
            lr += 1;
            row_off += n_cols;
        }
    }

    /// Fast AVX2 check for whether any element of `slice` is `NaN` (`_CMP_UNORD_Q`).
    ///
    /// Processes 32 `f32`s per iteration using 4 independent YMM accumulators (`~20 ns` for
    /// `64 × 32` floats), allowing pure-numerical tree kernels to execute with `MIXED_DEF = false`
    /// (`NO_NAN = true`) with exact `0`-ULP parity whenever the active batch contains no `NaN`s.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn slice_has_nan_f32_impl(slice: &[f32]) -> bool {
        let ptr = slice.as_ptr();
        let len = slice.len();
        let mut i = 0usize;
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        while i + 32 <= len {
            // SAFETY: `i + 32 <= len` keeps all four pointer offsets strictly inside `slice`.
            let p0 = unsafe { ptr.add(i) };
            // SAFETY: `i + 8 + 8 <= len`.
            let p1 = unsafe { ptr.add(i + 8) };
            // SAFETY: `i + 16 + 8 <= len`.
            let p2 = unsafe { ptr.add(i + 16) };
            // SAFETY: `i + 24 + 8 <= len`.
            let p3 = unsafe { ptr.add(i + 24) };
            // SAFETY: `p0` covers 8 `f32`s inside `slice`.
            let v0 = unsafe { _mm256_loadu_ps(p0) };
            // SAFETY: `p1` covers 8 `f32`s inside `slice`.
            let v1 = unsafe { _mm256_loadu_ps(p1) };
            // SAFETY: `p2` covers 8 `f32`s inside `slice`.
            let v2 = unsafe { _mm256_loadu_ps(p2) };
            // SAFETY: `p3` covers 8 `f32`s inside `slice`.
            let v3 = unsafe { _mm256_loadu_ps(p3) };
            acc0 = _mm256_or_ps(acc0, _mm256_cmp_ps::<_CMP_UNORD_Q>(v0, v0));
            acc1 = _mm256_or_ps(acc1, _mm256_cmp_ps::<_CMP_UNORD_Q>(v1, v1));
            acc2 = _mm256_or_ps(acc2, _mm256_cmp_ps::<_CMP_UNORD_Q>(v2, v2));
            acc3 = _mm256_or_ps(acc3, _mm256_cmp_ps::<_CMP_UNORD_Q>(v3, v3));
            i += 32;
        }
        let mut acc = _mm256_or_ps(_mm256_or_ps(acc0, acc1), _mm256_or_ps(acc2, acc3));
        while i + 8 <= len {
            // SAFETY: `i + 8 <= len` keeps `p` inside `slice`.
            let p = unsafe { ptr.add(i) };
            // SAFETY: `p` covers 8 `f32`s inside `slice`.
            let v = unsafe { _mm256_loadu_ps(p) };
            acc = _mm256_or_ps(acc, _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v));
            i += 8;
        }
        if _mm256_movemask_ps(acc) != 0 {
            return true;
        }
        while i < len {
            // SAFETY: `i < len` keeps `p` inside `slice`.
            let p = unsafe { ptr.add(i) };
            // SAFETY: `p` points to a live initialized `f32` inside `slice`.
            if unsafe { *p }.is_nan() {
                return true;
            }
            i += 1;
        }
        false
    }

    #[inline]
    pub(super) fn slice_has_nan_f32(slice: &[f32]) -> bool {
        assert!(
            std::arch::is_x86_feature_detected!("avx2"),
            "AVX2 NaN scan invoked without CPU support"
        );
        // SAFETY: Preceding `assert!` verified AVX2 support.
        unsafe { slice_has_nan_f32_impl(slice) }
    }

    /// Standard 3-stage AVX2 8×8 32-bit in-register matrix transpose (`r[t][lane]` <-> `r[lane][t]`).
    #[inline]
    #[target_feature(enable = "avx2")]
    pub(super) fn transpose_u32_8x8(r: &mut [__m256i; 8]) {
        let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
        let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
        let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
        let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
        let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
        let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
        let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
        let t7 = _mm256_unpackhi_epi32(r[6], r[7]);

        let s0 = _mm256_unpacklo_epi64(t0, t2);
        let s1 = _mm256_unpackhi_epi64(t0, t2);
        let s2 = _mm256_unpacklo_epi64(t1, t3);
        let s3 = _mm256_unpackhi_epi64(t1, t3);
        let s4 = _mm256_unpacklo_epi64(t4, t6);
        let s5 = _mm256_unpackhi_epi64(t4, t6);
        let s6 = _mm256_unpacklo_epi64(t5, t7);
        let s7 = _mm256_unpackhi_epi64(t5, t7);

        r[0] = _mm256_permute2x128_si256::<0x20>(s0, s4);
        r[1] = _mm256_permute2x128_si256::<0x20>(s1, s5);
        r[2] = _mm256_permute2x128_si256::<0x20>(s2, s6);
        r[3] = _mm256_permute2x128_si256::<0x20>(s3, s7);
        r[4] = _mm256_permute2x128_si256::<0x31>(s0, s4);
        r[5] = _mm256_permute2x128_si256::<0x31>(s1, s5);
        r[6] = _mm256_permute2x128_si256::<0x31>(s2, s6);
        r[7] = _mm256_permute2x128_si256::<0x31>(s3, s7);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn eval_tile_scalar_inlined<const D: usize, const MIXED_DEF: bool>(
        arr: &FlatArrayTreeF32,
        tile_data: &[f32],
        n_cols: usize,
        row_offsets: __m256i,
        tile_out: &mut [f64],
    ) {
        let tile_rows = tile_out.len();
        let tile_ptr = tile_data.as_ptr();
        let stride8 = 8 * n_cols;
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));
        let leaves_ptr = arr.leaves.as_ptr();

        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr + 16 <= tile_rows {
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_a = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_b = unsafe { tile_ptr.add(row_off + stride8) };
            // SAFETY: Caller guarantees `8 * n_cols <= i32::MAX` and `arr.features < n_cols`.
            let (la, lb) =
                unsafe { eval_16_leaves::<D, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) };
            let la_lo = _mm256_castsi256_si128(la);
            let la_hi = _mm256_extracti128_si256::<1>(la);
            let lb_lo = _mm256_castsi256_si128(lb);
            let lb_hi = _mm256_extracti128_si256::<1>(lb);
            // SAFETY: Lanes masked to `0..(1 << D) <= 64 == arr.leaves.len()`.
            let va_lo = unsafe { gather_f64x4(leaves_ptr, la_lo) };
            // SAFETY: Lanes masked to `0..(1 << D) <= 64`.
            let va_hi = unsafe { gather_f64x4(leaves_ptr, la_hi) };
            // SAFETY: Lanes masked to `0..(1 << D) <= 64`.
            let vb_lo = unsafe { gather_f64x4(leaves_ptr, lb_lo) };
            // SAFETY: Lanes masked to `0..(1 << D) <= 64`.
            let vb_hi = unsafe { gather_f64x4(leaves_ptr, lb_hi) };
            let out_chunk = &mut tile_out[lr..lr + 16];
            add_store_f64x4((&mut out_chunk[0..4]).try_into().unwrap(), va_lo);
            add_store_f64x4((&mut out_chunk[4..8]).try_into().unwrap(), va_hi);
            add_store_f64x4((&mut out_chunk[8..12]).try_into().unwrap(), vb_lo);
            add_store_f64x4((&mut out_chunk[12..16]).try_into().unwrap(), vb_hi);
            lr += 16;
            row_off += 16 * n_cols;
        }
        if lr + 8 <= tile_rows {
            // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
            let base = unsafe { tile_ptr.add(row_off) };
            // SAFETY: Caller guarantees `8 * n_cols <= i32::MAX` and `arr.features < n_cols`.
            let leaves_idx =
                unsafe { eval_8_leaves::<D, MIXED_DEF>(arr, base, row_offsets, elem0) };
            let l_lo = _mm256_castsi256_si128(leaves_idx);
            let l_hi = _mm256_extracti128_si256::<1>(leaves_idx);
            // SAFETY: Lanes masked to `0..(1 << D) <= 64`.
            let v_lo = unsafe { gather_f64x4(leaves_ptr, l_lo) };
            // SAFETY: Lanes masked to `0..(1 << D) <= 64`.
            let v_hi = unsafe { gather_f64x4(leaves_ptr, l_hi) };
            let out_chunk = &mut tile_out[lr..lr + 8];
            add_store_f64x4((&mut out_chunk[0..4]).try_into().unwrap(), v_lo);
            add_store_f64x4((&mut out_chunk[4..8]).try_into().unwrap(), v_hi);
            lr += 8;
            row_off += stride8;
        }
        while lr < tile_rows {
            let row = &tile_data[row_off..row_off + n_cols];
            // SAFETY: Caller guarantees `arr.features[1..(1 << D)] < n_cols`.
            tile_out[lr] += unsafe { eval_1_scalar::<D, MIXED_DEF>(arr, row) };
            lr += 1;
            row_off += n_cols;
        }
    }

    /// Stack-resident scratch for micro-batch (`16 <= B < 128`) AVX2 evaluation including
    /// Hybrid Top-6 (`d > 6`) leaf-wise trees without allocating an unused `f64` [`FlatArrayTree`].
    pub(super) struct MicroBatchAvx2Scratch {
        arr: FlatArrayTreeF32,
        src_nodes: [u32; ARRAY_TREE_MAX_HEAP_NODES],
        cont_nodes: [u32; ARRAY_TREE_MAX_LEAVES],
        tile_vals: [f64; HYBRID_SUB_TILE],
        tail_rows: [u16; HYBRID_SUB_TILE],
        tail_nodes: [u32; HYBRID_SUB_TILE],
    }

    impl MicroBatchAvx2Scratch {
        #[inline]
        pub(super) const fn new() -> Self {
            Self {
                arr: FlatArrayTreeF32::empty(),
                src_nodes: [0; ARRAY_TREE_MAX_HEAP_NODES],
                cont_nodes: [0; ARRAY_TREE_MAX_LEAVES],
                tile_vals: [0.0; HYBRID_SUB_TILE],
                tail_rows: [0; HYBRID_SUB_TILE],
                tail_nodes: [0; HYBRID_SUB_TILE],
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_micro_batch_scalar_impl<const NO_NAN: bool>(
        trees: &[FlatTree],
        base_score: f64,
        post_transform: PostTransform,
        raw_margin: bool,
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        ms: &mut MicroBatchAvx2Scratch,
    ) {
        let tile_rows = tile_out.len();
        tile_out.fill(base_score);
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let rm_src = RowMajorSource {
            data,
            n_rows: data.len() / n_cols,
            n_cols,
        };

        for tree in trees {
            let nodes = tree.nodes();
            let d = tree.max_depth();
            if d == 0 {
                let leaf_val = nodes[0].threshold_or_value;
                for acc in tile_out.iter_mut() {
                    *acc += leaf_val;
                }
                continue;
            }
            let min_rows = flat_tree_min_simd_tile_rows(d, tree.num_leaves(), 8);
            if d <= ARRAY_TREE_MAX_DEPTH as u32 && tile_rows >= min_rows {
                let du = d as usize;
                let any_dr = match tree_num_cmp_mode(tree) {
                    // SAFETY: `tree` is validated fast-numerical with `1 <= d <= 6`.
                    NUM_CMP_LE => unsafe {
                        ms.arr.load_from_flat_tree_fast::<NUM_CMP_LE, NO_NAN>(
                            nodes,
                            du,
                            &mut ms.src_nodes,
                        )
                    },
                    // SAFETY: `tree` is validated fast-numerical with `1 <= d <= 6`.
                    NUM_CMP_LT => unsafe {
                        ms.arr.load_from_flat_tree_fast::<NUM_CMP_LT, NO_NAN>(
                            nodes,
                            du,
                            &mut ms.src_nodes,
                        )
                    },
                    // SAFETY: `tree` is validated fast-numerical with `1 <= d <= 6`.
                    _ => unsafe {
                        ms.arr.load_from_flat_tree_fast::<NUM_CMP_MIXED, NO_NAN>(
                            nodes,
                            du,
                            &mut ms.src_nodes,
                        )
                    },
                };
                if NO_NAN || !any_dr {
                    match du {
                        // SAFETY: Caller verified row/feature bounds and `8 * n_cols <= i32::MAX`.
                        1 => unsafe {
                            eval_tile_scalar_inlined::<1, false>(
                                &ms.arr,
                                tile_data,
                                n_cols,
                                row_offsets,
                                tile_out,
                            );
                        },
                        // SAFETY: Caller verified bounds.
                        2 => unsafe {
                            eval_tile_scalar_inlined::<2, false>(
                                &ms.arr,
                                tile_data,
                                n_cols,
                                row_offsets,
                                tile_out,
                            );
                        },
                        // SAFETY: Caller verified bounds.
                        3 => unsafe {
                            eval_tile_scalar_inlined::<3, false>(
                                &ms.arr,
                                tile_data,
                                n_cols,
                                row_offsets,
                                tile_out,
                            );
                        },
                        // SAFETY: Caller verified bounds.
                        4 => unsafe {
                            eval_tile_scalar_inlined::<4, false>(
                                &ms.arr,
                                tile_data,
                                n_cols,
                                row_offsets,
                                tile_out,
                            );
                        },
                        // SAFETY: Caller verified bounds.
                        5 => unsafe {
                            eval_tile_scalar_inlined::<5, false>(
                                &ms.arr,
                                tile_data,
                                n_cols,
                                row_offsets,
                                tile_out,
                            );
                        },
                        // SAFETY: Caller verified bounds.
                        _ => unsafe {
                            eval_tile_scalar_inlined::<6, false>(
                                &ms.arr,
                                tile_data,
                                n_cols,
                                row_offsets,
                                tile_out,
                            );
                        },
                    }
                } else {
                    match du {
                        // SAFETY: Caller verified bounds.
                        1 => unsafe {
                            eval_tile_scalar_inlined::<1, true>(
                                &ms.arr,
                                tile_data,
                                n_cols,
                                row_offsets,
                                tile_out,
                            );
                        },
                        // SAFETY: Caller verified bounds.
                        2 => unsafe {
                            eval_tile_scalar_inlined::<2, true>(
                                &ms.arr,
                                tile_data,
                                n_cols,
                                row_offsets,
                                tile_out,
                            );
                        },
                        // SAFETY: Caller verified bounds.
                        3 => unsafe {
                            eval_tile_scalar_inlined::<3, true>(
                                &ms.arr,
                                tile_data,
                                n_cols,
                                row_offsets,
                                tile_out,
                            );
                        },
                        // SAFETY: Caller verified bounds.
                        4 => unsafe {
                            eval_tile_scalar_inlined::<4, true>(
                                &ms.arr,
                                tile_data,
                                n_cols,
                                row_offsets,
                                tile_out,
                            );
                        },
                        // SAFETY: Caller verified bounds.
                        5 => unsafe {
                            eval_tile_scalar_inlined::<5, true>(
                                &ms.arr,
                                tile_data,
                                n_cols,
                                row_offsets,
                                tile_out,
                            );
                        },
                        // SAFETY: Caller verified bounds.
                        _ => unsafe {
                            eval_tile_scalar_inlined::<6, true>(
                                &ms.arr,
                                tile_data,
                                n_cols,
                                row_offsets,
                                tile_out,
                            );
                        },
                    }
                }
            } else if d > ARRAY_TREE_MAX_DEPTH as u32 && tile_rows >= min_rows {
                let cmp_mode = tree_num_cmp_mode(tree);
                let (cont_mask, any_dr) = match cmp_mode {
                    // SAFETY: `tree` is validated fast-numerical with `d > 6`.
                    NUM_CMP_LE => unsafe {
                        ms.arr
                            .load_from_flat_tree_hybrid_fast::<NUM_CMP_LE, NO_NAN>(
                                nodes,
                                &mut ms.src_nodes,
                                &mut ms.cont_nodes,
                            )
                    },
                    // SAFETY: Same contract.
                    NUM_CMP_LT => unsafe {
                        ms.arr
                            .load_from_flat_tree_hybrid_fast::<NUM_CMP_LT, NO_NAN>(
                                nodes,
                                &mut ms.src_nodes,
                                &mut ms.cont_nodes,
                            )
                    },
                    // SAFETY: Same contract.
                    _ => unsafe {
                        ms.arr
                            .load_from_flat_tree_hybrid_fast::<NUM_CMP_MIXED, NO_NAN>(
                                nodes,
                                &mut ms.src_nodes,
                                &mut ms.cont_nodes,
                            )
                    },
                };
                eval_loaded_hybrid_scalar_mode(
                    &ms.arr,
                    &ms.cont_nodes,
                    cont_mask,
                    any_dr && !NO_NAN,
                    NO_NAN,
                    cmp_mode,
                    tree.n_features(),
                    nodes,
                    data,
                    n_cols,
                    row_start,
                    tile_out,
                    &mut ms.tile_vals,
                    &mut ms.tail_rows,
                    &mut ms.tail_nodes,
                );
            } else {
                // SAFETY: Caller verified row/feature bounds and `NO_NAN` invariant.
                unsafe {
                    eval_pointer_tree_tile_scalar_auto_mode::<NO_NAN, _>(
                        tree, &rm_src, row_start, tile_out,
                    );
                }
            }
        }
        if !raw_margin {
            apply_post_transform_scalar(post_transform, tile_out);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_micro_batch_scalar(
        trees: &[FlatTree],
        base_score: f64,
        post_transform: PostTransform,
        raw_margin: bool,
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        ms: &mut MicroBatchAvx2Scratch,
    ) {
        assert!(
            std::arch::is_x86_feature_detected!("avx2"),
            "AVX2 dispatch invoked without CPU support"
        );
        let tile_rows = tile_out.len();
        if tile_rows == 0 {
            return;
        }
        assert!(n_cols <= (i32::MAX as usize) / 8);
        assert!(
            row_start
                .checked_add(tile_rows)
                .and_then(|end| end.checked_mul(n_cols))
                .is_some_and(|n| n <= data.len()),
            "validated micro-batch row bounds violated"
        );
        for tree in trees {
            if tree.max_depth() > 0 {
                assert!(
                    tree.n_features() <= n_cols,
                    "validated micro-batch feature bounds violated"
                );
            }
        }
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        // SAFETY: Preceding `assert!` verified AVX2 support.
        let has_nan = unsafe { slice_has_nan_f32_impl(tile_data) };
        if !has_nan {
            // SAFETY: Upfront `assert!`s verify AVX2, row/feature bounds, and `has_nan == false`.
            unsafe {
                eval_micro_batch_scalar_impl::<true>(
                    trees,
                    base_score,
                    post_transform,
                    raw_margin,
                    data,
                    n_cols,
                    row_start,
                    tile_out,
                    ms,
                );
            }
        } else {
            // SAFETY: Upfront `assert!`s verify AVX2 and row/feature bounds.
            unsafe {
                eval_micro_batch_scalar_impl::<false>(
                    trees,
                    base_score,
                    post_transform,
                    raw_margin,
                    data,
                    n_cols,
                    row_start,
                    tile_out,
                    ms,
                );
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn eval_16_flat_lids<const MIXED_DEF: bool>(
        arr: &FlatArrayTreeF32,
        slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
        depth: usize,
        base_a: *const f32,
        base_b: *const f32,
        row_offsets: __m256i,
        elem0: __m256i,
    ) -> (__m256i, __m256i) {
        let (sa, sb) = match depth {
            // SAFETY: Caller guarantees `base_a`/`base_b` cover `8 * n_cols <= i32::MAX` and feature bounds.
            1 => unsafe { eval_16_leaves::<1, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) },
            // SAFETY: Same contract.
            2 => unsafe { eval_16_leaves::<2, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) },
            // SAFETY: Same contract.
            3 => unsafe { eval_16_leaves::<3, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) },
            // SAFETY: Same contract.
            4 => unsafe { eval_16_leaves::<4, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) },
            // SAFETY: Same contract.
            5 => unsafe { eval_16_leaves::<5, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) },
            // SAFETY: Same contract.
            _ => unsafe { eval_16_leaves::<6, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) },
        };
        let lid_ptr = slot_lids.as_ptr().cast::<i32>();
        // SAFETY: `sa` lanes are masked to `0..(1 << depth) <= 64 == slot_lids.len()`.
        let la = unsafe { gather_u32(lid_ptr, sa) };
        // SAFETY: `sb` lanes are masked to `0..(1 << depth) <= 64 == slot_lids.len()`.
        let lb = unsafe { gather_u32(lid_ptr, sb) };
        (la, lb)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn eval_8_flat_lids<const MIXED_DEF: bool>(
        arr: &FlatArrayTreeF32,
        slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
        depth: usize,
        base: *const f32,
        row_offsets: __m256i,
        elem0: __m256i,
    ) -> __m256i {
        let s = match depth {
            // SAFETY: Caller guarantees `base` covers `8 * n_cols <= i32::MAX` and feature bounds.
            1 => unsafe { eval_8_leaves::<1, MIXED_DEF>(arr, base, row_offsets, elem0) },
            // SAFETY: Same contract.
            2 => unsafe { eval_8_leaves::<2, MIXED_DEF>(arr, base, row_offsets, elem0) },
            // SAFETY: Same contract.
            3 => unsafe { eval_8_leaves::<3, MIXED_DEF>(arr, base, row_offsets, elem0) },
            // SAFETY: Same contract.
            4 => unsafe { eval_8_leaves::<4, MIXED_DEF>(arr, base, row_offsets, elem0) },
            // SAFETY: Same contract.
            5 => unsafe { eval_8_leaves::<5, MIXED_DEF>(arr, base, row_offsets, elem0) },
            // SAFETY: Same contract.
            _ => unsafe { eval_8_leaves::<6, MIXED_DEF>(arr, base, row_offsets, elem0) },
        };
        let lid_ptr = slot_lids.as_ptr().cast::<i32>();
        // SAFETY: `s` lanes are masked to `0..(1 << depth) <= 64 == slot_lids.len()`.
        unsafe { gather_u32(lid_ptr, s) }
    }

    #[inline(always)]
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    unsafe fn eval_1_flat_lid<const MIXED_DEF: bool>(
        arr: &FlatArrayTreeF32,
        slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
        depth: usize,
        row: &[f32],
    ) -> u32 {
        let mut idx = 1usize;
        for _ in 0..depth {
            // SAFETY: `idx < 64` at every level `0..depth` (`depth <= 6`).
            let feat = unsafe { *arr.features.get_unchecked(idx) } as usize;
            // SAFETY: `idx < 64`.
            let thresh = unsafe { *arr.thresholds.get_unchecked(idx) };
            // SAFETY: Caller guarantees every materialized `feat < row.len()`.
            let val = unsafe { *row.get_unchecked(feat) };
            let go_right = if MIXED_DEF {
                // SAFETY: `idx < 64`.
                let dr = unsafe { *arr.def_right_mask.get_unchecked(idx) } != 0;
                if dr { !(val <= thresh) } else { val > thresh }
            } else {
                val > thresh
            };
            idx = (idx << 1) | usize::from(go_right);
        }
        let leaf_mask = (1usize << depth) - 1;
        // SAFETY: `leaf_mask < 64 == slot_lids.len()`.
        unsafe { *slot_lids.get_unchecked(idx & leaf_mask) }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_rm_leaf_batch_flat_impl<const MIXED_DEF: bool>(
        arrs: &[FlatArrayTreeF32; 8],
        slot_lids: &[[u32; ARRAY_TREE_MAX_LEAVES]; 8],
        depths: &[usize; 8],
        batch_len: usize,
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        chunk_leaves: &mut [u32],
        num_trees: usize,
        tree_col_start: usize,
    ) {
        let chunk_rows = chunk_leaves.len() / num_trees;
        let tile_data = &data[row_start * n_cols..(row_start + chunk_rows) * n_cols];
        let tile_ptr = tile_data.as_ptr();
        let stride8 = 8 * n_cols;
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0s: [__m256i; 8] = core::array::from_fn(|b| {
            let f = if b < batch_len {
                arrs[b].features[1]
            } else {
                0
            };
            _mm256_add_epi32(row_offsets, _mm256_set1_epi32(f as i32))
        });

        let zero = _mm256_setzero_si256();
        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr + 16 <= chunk_rows {
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_a = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_b = unsafe { tile_ptr.add(row_off + stride8) };
            let mut cols_a = [zero; 8];
            let mut cols_b = [zero; 8];
            for b in 0..batch_len {
                // SAFETY: Caller guarantees row/feature bounds and `8 * n_cols <= i32::MAX`.
                let (la, lb) = unsafe {
                    eval_16_flat_lids::<MIXED_DEF>(
                        &arrs[b],
                        &slot_lids[b],
                        depths[b],
                        base_a,
                        base_b,
                        row_offsets,
                        elem0s[b],
                    )
                };
                cols_a[b] = la;
                cols_b[b] = lb;
            }
            transpose_u32_8x8(&mut cols_a);
            transpose_u32_8x8(&mut cols_b);
            if batch_len == 8 {
                for (lane, &row_v) in cols_a.iter().enumerate() {
                    let off = (lr + lane) * num_trees + tree_col_start;
                    store_u32x8((&mut chunk_leaves[off..off + 8]).try_into().unwrap(), row_v);
                }
                for (lane, &row_v) in cols_b.iter().enumerate() {
                    let off = (lr + 8 + lane) * num_trees + tree_col_start;
                    store_u32x8((&mut chunk_leaves[off..off + 8]).try_into().unwrap(), row_v);
                }
            } else {
                let mut tmp = [0u32; 8];
                for (lane, &row_v) in cols_a.iter().enumerate() {
                    store_u32x8(&mut tmp, row_v);
                    let off = (lr + lane) * num_trees + tree_col_start;
                    chunk_leaves[off..off + batch_len].copy_from_slice(&tmp[..batch_len]);
                }
                for (lane, &row_v) in cols_b.iter().enumerate() {
                    store_u32x8(&mut tmp, row_v);
                    let off = (lr + 8 + lane) * num_trees + tree_col_start;
                    chunk_leaves[off..off + batch_len].copy_from_slice(&tmp[..batch_len]);
                }
            }
            lr += 16;
            row_off += 16 * n_cols;
        }
        if lr + 8 <= chunk_rows {
            // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
            let base = unsafe { tile_ptr.add(row_off) };
            let mut cols = [zero; 8];
            for b in 0..batch_len {
                // SAFETY: Caller guarantees row/feature bounds and `8 * n_cols <= i32::MAX`.
                cols[b] = unsafe {
                    eval_8_flat_lids::<MIXED_DEF>(
                        &arrs[b],
                        &slot_lids[b],
                        depths[b],
                        base,
                        row_offsets,
                        elem0s[b],
                    )
                };
            }
            transpose_u32_8x8(&mut cols);
            if batch_len == 8 {
                for (lane, &row_v) in cols.iter().enumerate() {
                    let off = (lr + lane) * num_trees + tree_col_start;
                    store_u32x8((&mut chunk_leaves[off..off + 8]).try_into().unwrap(), row_v);
                }
            } else {
                let mut tmp = [0u32; 8];
                for (lane, &row_v) in cols.iter().enumerate() {
                    store_u32x8(&mut tmp, row_v);
                    let off = (lr + lane) * num_trees + tree_col_start;
                    chunk_leaves[off..off + batch_len].copy_from_slice(&tmp[..batch_len]);
                }
            }
            lr += 8;
            row_off += stride8;
        }
        while lr < chunk_rows {
            let row = &tile_data[row_off..row_off + n_cols];
            let off = lr * num_trees + tree_col_start;
            for b in 0..batch_len {
                // SAFETY: Caller guarantees `arrs[b].features < n_cols`.
                chunk_leaves[off + b] = unsafe {
                    eval_1_flat_lid::<MIXED_DEF>(&arrs[b], &slot_lids[b], depths[b], row)
                };
            }
            lr += 1;
            row_off += n_cols;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_rm_leaf_batch_flat(
        arrs: &[FlatArrayTreeF32; 8],
        slot_lids: &[[u32; ARRAY_TREE_MAX_LEAVES]; 8],
        depths: &[usize; 8],
        batch_len: usize,
        any_default_right: bool,
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        chunk_leaves: &mut [u32],
        num_trees: usize,
        tree_col_start: usize,
    ) {
        assert!(std::arch::is_x86_feature_detected!("avx2"));
        assert!((1..=8).contains(&batch_len));
        assert!(
            num_trees >= 1
                && tree_col_start + batch_len <= num_trees
                && chunk_leaves.len().is_multiple_of(num_trees)
        );
        assert!(n_cols <= (i32::MAX as usize) / 8);
        let chunk_rows = chunk_leaves.len() / num_trees;
        assert!(
            row_start
                .checked_add(chunk_rows)
                .and_then(|end| end.checked_mul(n_cols))
                .is_some_and(|n| n <= data.len())
        );
        for b in 0..batch_len {
            assert!((1..=ARRAY_TREE_MAX_DEPTH).contains(&depths[b]));
            for &feat in &arrs[b].features[1..(1usize << depths[b])] {
                assert!((feat as usize) < n_cols);
            }
        }
        if any_default_right {
            // SAFETY: Upfront `assert!`s verify AVX2 and all row/feature/slot bounds.
            unsafe {
                eval_rm_leaf_batch_flat_impl::<true>(
                    arrs,
                    slot_lids,
                    depths,
                    batch_len,
                    data,
                    n_cols,
                    row_start,
                    chunk_leaves,
                    num_trees,
                    tree_col_start,
                );
            }
        } else {
            // SAFETY: Upfront `assert!`s verify AVX2 and all row/feature/slot bounds.
            unsafe {
                eval_rm_leaf_batch_flat_impl::<false>(
                    arrs,
                    slot_lids,
                    depths,
                    batch_len,
                    data,
                    n_cols,
                    row_start,
                    chunk_leaves,
                    num_trees,
                    tree_col_start,
                );
            }
        }
    }

    pub(super) fn eval_loaded_scalar(
        arr: &FlatArrayTreeF32,
        depth: usize,
        any_default_right: bool,
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
    ) {
        assert!(
            std::arch::is_x86_feature_detected!("avx2"),
            "AVX2 dispatch invoked without CPU support"
        );
        let eval_fn: unsafe fn(&FlatArrayTreeF32, &[f32], usize, usize, &mut [f64]) =
            match (depth, any_default_right) {
                (1, false) => eval_tile_scalar::<1, false>,
                (1, true) => eval_tile_scalar::<1, true>,
                (2, false) => eval_tile_scalar::<2, false>,
                (2, true) => eval_tile_scalar::<2, true>,
                (3, false) => eval_tile_scalar::<3, false>,
                (3, true) => eval_tile_scalar::<3, true>,
                (4, false) => eval_tile_scalar::<4, false>,
                (4, true) => eval_tile_scalar::<4, true>,
                (5, false) => eval_tile_scalar::<5, false>,
                (5, true) => eval_tile_scalar::<5, true>,
                (_, false) => eval_tile_scalar::<6, false>,
                (_, true) => eval_tile_scalar::<6, true>,
            };
        // SAFETY: Preceding `assert!` verified AVX2 support, caller verified row/feature bounds
        // and `8 * n_cols <= i32::MAX`, and `arr` was populated from validated `FlatTree::nodes()`.
        unsafe { eval_fn(arr, data, n_cols, row_start, tile_out) };
    }

    pub(super) fn dispatch_scalar(
        scratch: &mut ArrayTreeScratch,
        nodes: &[TreeNode],
        depth: usize,
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
    ) {
        let any_default_right = scratch.load_from_flat_tree_f32(nodes, depth);
        eval_loaded_scalar(
            &scratch.tree_f32,
            depth,
            any_default_right,
            data,
            n_cols,
            row_start,
            tile_out,
        );
    }

    type EvalMultiF32Fn =
        unsafe fn(&FlatArrayTreeF32, &[f32], usize, usize, &mut [f64], usize, usize);

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_loaded_multi(
        arr: &FlatArrayTreeF32,
        depth: usize,
        any_default_right: bool,
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
        out_idx: usize,
    ) {
        assert!(
            std::arch::is_x86_feature_detected!("avx2"),
            "AVX2 dispatch invoked without CPU support"
        );
        let eval_fn: EvalMultiF32Fn = match (depth, any_default_right) {
            (1, false) => eval_tile_multi::<1, false>,
            (1, true) => eval_tile_multi::<1, true>,
            (2, false) => eval_tile_multi::<2, false>,
            (2, true) => eval_tile_multi::<2, true>,
            (3, false) => eval_tile_multi::<3, false>,
            (3, true) => eval_tile_multi::<3, true>,
            (4, false) => eval_tile_multi::<4, false>,
            (4, true) => eval_tile_multi::<4, true>,
            (5, false) => eval_tile_multi::<5, false>,
            (5, true) => eval_tile_multi::<5, true>,
            (_, false) => eval_tile_multi::<6, false>,
            (_, true) => eval_tile_multi::<6, true>,
        };
        // SAFETY: Preceding `assert!` verified AVX2 support, caller verified row/feature/channel
        // bounds and `8 * n_cols <= i32::MAX`, and `arr` was populated from validated `FlatTree`.
        unsafe {
            eval_fn(arr, data, n_cols, row_start, tile_out, num_outputs, out_idx);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_multi(
        scratch: &mut ArrayTreeScratch,
        nodes: &[TreeNode],
        depth: usize,
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
        out_idx: usize,
    ) {
        let any_default_right = scratch.load_from_flat_tree_f32(nodes, depth);
        eval_loaded_multi(
            &scratch.tree_f32,
            depth,
            any_default_right,
            data,
            n_cols,
            row_start,
            tile_out,
            num_outputs,
            out_idx,
        );
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn store_f64x4(dst: &mut [f64; 4], vals: __m256d) {
        let ptr = core::ptr::from_mut(dst).cast::<f64>();
        // SAFETY: `dst` is a live exclusive reference to `[f64; 4]` (32 bytes, full provenance).
        unsafe { _mm256_storeu_pd(ptr, vals) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn add_f64x8_in_place(dst: &mut [f64; 8], vals: &[f64; 8]) {
        let v_lo_ptr = core::ptr::from_ref(vals).cast::<f64>();
        // SAFETY: `vals` is a live shared reference to `[f64; 8]`, so lanes `0..4` are readable.
        let v_lo = unsafe { _mm256_loadu_pd(v_lo_ptr) };
        // SAFETY: `vals` has length 8, so offset `4` stays within `[f64; 8]` provenance.
        let v_hi_ptr = unsafe { v_lo_ptr.add(4) };
        // SAFETY: `v_hi_ptr` points to lanes `4..8` of live `[f64; 8]`.
        let v_hi = unsafe { _mm256_loadu_pd(v_hi_ptr) };
        add_store_f64x4((&mut dst[0..4]).try_into().unwrap(), v_lo);
        add_store_f64x4((&mut dst[4..8]).try_into().unwrap(), v_hi);
    }

    #[inline(always)]
    const fn any_cont_u32x8(cont_mask: u64, slots: &[u32; 8]) -> bool {
        (((cont_mask >> slots[0])
            | (cont_mask >> slots[1])
            | (cont_mask >> slots[2])
            | (cont_mask >> slots[3])
            | (cont_mask >> slots[4])
            | (cont_mask >> slots[5])
            | (cont_mask >> slots[6])
            | (cont_mask >> slots[7]))
            & 1)
            != 0
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn finish_f32_1_leaf_node_from_idx_mode<const CMP: u8, const NO_NAN: bool>(
        nodes: &[TreeNode],
        mut idx: usize,
        row_ptr: *const f32,
    ) -> &TreeNode {
        loop {
            debug_assert!(idx < nodes.len());
            // SAFETY: Validated `FlatTree` child indices and caller initial `idx` are `< nodes.len()`.
            let node = unsafe { nodes.get_unchecked(idx) };
            if node.is_leaf() {
                return node;
            }
            // SAFETY: `FlatTree::try_new` validates `node.feature < tree.n_features() <= n_cols`.
            let elem_ptr = unsafe { row_ptr.add(node.feature as usize) };
            // SAFETY: `elem_ptr` points to an initialized `f32` inside `tile_data`.
            let val = f64::from(unsafe { *elem_ptr });
            idx = step_numerical_val_mode::<CMP, NO_NAN>(node, val);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(in crate::tree) unsafe fn finish_f32_1_leaf_node_from_internal_mode<
        const CMP: u8,
        const NO_NAN: bool,
    >(
        nodes: &[TreeNode],
        idx: usize,
        row_ptr: *const f32,
    ) -> &TreeNode {
        debug_assert!(idx < nodes.len());
        // SAFETY: Caller guarantees `idx < nodes.len()` and `!nodes[idx].is_leaf()`.
        let first = unsafe { nodes.get_unchecked(idx) };
        debug_assert!(!first.is_leaf());
        // SAFETY: `FlatTree::try_new` validates `first.feature < tree.n_features() <= n_cols`.
        let elem_ptr = unsafe { row_ptr.add(first.feature as usize) };
        // SAFETY: `elem_ptr` points to an initialized `f32` inside `tile_data`.
        let val = f64::from(unsafe { *elem_ptr });
        let cur = step_numerical_val_mode::<CMP, NO_NAN>(first, val);
        // SAFETY: Validated `FlatTree` child index `< nodes.len()` and feature bounds hold.
        unsafe { finish_f32_1_leaf_node_from_idx_mode::<CMP, NO_NAN>(nodes, cur, row_ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn finish_f32_1_leaf_node_from_internal<const CMP: u8>(
        nodes: &[TreeNode],
        idx: usize,
        row_ptr: *const f32,
    ) -> &TreeNode {
        // SAFETY: Caller upholds the identical contract with `NO_NAN == false`.
        unsafe { finish_f32_1_leaf_node_from_internal_mode::<CMP, false>(nodes, idx, row_ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(in crate::tree) unsafe fn finish_f32_4_leaf_nodes_rows_mode<
        const CMP: u8,
        const KNOWN_INTERNAL: bool,
        const NO_NAN: bool,
    >(
        nodes: &[TreeNode],
        mut idx: [usize; 4],
        row_ptrs: [*const f32; 4],
    ) -> [&TreeNode; 4] {
        if KNOWN_INTERNAL {
            for k in 0..4 {
                // SAFETY: Caller guarantees `idx[k] < nodes.len()` is a validated internal node.
                let node = unsafe { nodes.get_unchecked(idx[k]) };
                debug_assert!(!node.is_leaf());
                // SAFETY: `node.feature < tree.n_features() <= n_cols` within `row_ptrs[k]`.
                let elem_ptr = unsafe { row_ptrs[k].add(node.feature as usize) };
                // SAFETY: `elem_ptr` points to an initialized `f32` inside `tile_data`.
                let val = f64::from(unsafe { *elem_ptr });
                idx[k] = step_numerical_val_mode::<CMP, NO_NAN>(node, val);
            }
        }
        let burst_checks = LOCKSTEP_BURST_LEVELS + usize::from(!KNOWN_INTERNAL);
        for _ in 0..burst_checks {
            let ns: [&TreeNode; 4] = core::array::from_fn(|k| {
                // SAFETY: Validated `FlatTree` child indices and leaf self-loops keep `idx[k] < nodes.len()`.
                unsafe { nodes.get_unchecked(idx[k]) }
            });
            let all_leaf = ns[0].flags & ns[1].flags & ns[2].flags & ns[3].flags;
            if (all_leaf & NODE_FLAG_IS_LEAF) != 0 {
                return ns;
            }
            for k in 0..4 {
                let node = ns[k];
                // SAFETY: `FlatTree` enforces `node.feature == 0 < n_cols` on leaves and
                // `node.feature < tree.n_features() <= n_cols` on internal nodes.
                let elem_ptr = unsafe { row_ptrs[k].add(node.feature as usize) };
                // SAFETY: `elem_ptr` points to an initialized `f32` inside `tile_data`.
                let val = f64::from(unsafe { *elem_ptr });
                let next = step_numerical_val_mode::<CMP, NO_NAN>(node, val);
                idx[k] = if node.is_leaf() { idx[k] } else { next };
            }
        }
        core::array::from_fn(|k| {
            // SAFETY: `idx[k] < nodes.len()` and `row_ptrs[k]` covers `n_cols` live `f32`s.
            unsafe {
                finish_f32_1_leaf_node_from_idx_mode::<CMP, NO_NAN>(nodes, idx[k], row_ptrs[k])
            }
        })
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn finish_f32_4_leaf_nodes_rows<const CMP: u8, const KNOWN_INTERNAL: bool>(
        nodes: &[TreeNode],
        idx: [usize; 4],
        row_ptrs: [*const f32; 4],
    ) -> [&TreeNode; 4] {
        // SAFETY: Caller upholds the identical contract with `NO_NAN == false`.
        unsafe {
            finish_f32_4_leaf_nodes_rows_mode::<CMP, KNOWN_INTERNAL, false>(nodes, idx, row_ptrs)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(in crate::tree) unsafe fn finish_f32_8_leaf_nodes_rows_mode<
        const CMP: u8,
        const KNOWN_INTERNAL: bool,
        const NO_NAN: bool,
    >(
        nodes: &[TreeNode],
        mut idx: [usize; 8],
        row_ptrs: [*const f32; 8],
    ) -> [&TreeNode; 8] {
        if KNOWN_INTERNAL {
            for k in 0..8 {
                // SAFETY: Caller guarantees `idx[k] < nodes.len()` is a validated internal node.
                let node = unsafe { nodes.get_unchecked(idx[k]) };
                debug_assert!(!node.is_leaf());
                // SAFETY: `node.feature < tree.n_features() <= n_cols` within `row_ptrs[k]`.
                let elem_ptr = unsafe { row_ptrs[k].add(node.feature as usize) };
                // SAFETY: `elem_ptr` points to an initialized `f32` inside `tile_data`.
                let val = f64::from(unsafe { *elem_ptr });
                idx[k] = step_numerical_val_mode::<CMP, NO_NAN>(node, val);
            }
        }
        let burst_checks = LOCKSTEP_BURST_LEVELS + usize::from(!KNOWN_INTERNAL);
        for _ in 0..burst_checks {
            let ns: [&TreeNode; 8] = core::array::from_fn(|k| {
                // SAFETY: Validated `FlatTree` child indices and leaf self-loops keep `idx[k] < nodes.len()`.
                unsafe { nodes.get_unchecked(idx[k]) }
            });
            let all_leaf = ns[0].flags
                & ns[1].flags
                & ns[2].flags
                & ns[3].flags
                & ns[4].flags
                & ns[5].flags
                & ns[6].flags
                & ns[7].flags;
            if (all_leaf & NODE_FLAG_IS_LEAF) != 0 {
                return ns;
            }
            for k in 0..8 {
                let node = ns[k];
                // SAFETY: `FlatTree` enforces `node.feature == 0 < n_cols` on leaves and
                // `node.feature < tree.n_features() <= n_cols` on internal nodes.
                let elem_ptr = unsafe { row_ptrs[k].add(node.feature as usize) };
                // SAFETY: `elem_ptr` points to an initialized `f32` inside `tile_data`.
                let val = f64::from(unsafe { *elem_ptr });
                let next = step_numerical_val_mode::<CMP, NO_NAN>(node, val);
                idx[k] = if node.is_leaf() { idx[k] } else { next };
            }
        }
        core::array::from_fn(|k| {
            // SAFETY: `idx[k] < nodes.len()` and `row_ptrs[k]` covers `n_cols` live `f32`s.
            unsafe {
                finish_f32_1_leaf_node_from_idx_mode::<CMP, NO_NAN>(nodes, idx[k], row_ptrs[k])
            }
        })
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn finish_f32_8_leaf_nodes_rows<const CMP: u8, const KNOWN_INTERNAL: bool>(
        nodes: &[TreeNode],
        idx: [usize; 8],
        row_ptrs: [*const f32; 8],
    ) -> [&TreeNode; 8] {
        // SAFETY: Caller upholds the identical contract with `NO_NAN == false`.
        unsafe {
            finish_f32_8_leaf_nodes_rows_mode::<CMP, KNOWN_INTERNAL, false>(nodes, idx, row_ptrs)
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    pub(in crate::tree) unsafe fn finish_f32_16_leaf_nodes_rows_mode<
        const CMP: u8,
        const KNOWN_INTERNAL: bool,
        const NO_NAN: bool,
    >(
        nodes: &[TreeNode],
        mut idx: [usize; 16],
        row_ptrs: [*const f32; 16],
    ) -> [&TreeNode; 16] {
        if KNOWN_INTERNAL {
            for k in 0..16 {
                // SAFETY: Caller guarantees `idx[k] < nodes.len()` is a validated internal node.
                let node = unsafe { nodes.get_unchecked(idx[k]) };
                debug_assert!(!node.is_leaf());
                // SAFETY: `node.feature < tree.n_features() <= n_cols` within `row_ptrs[k]`.
                let elem_ptr = unsafe { row_ptrs[k].add(node.feature as usize) };
                // SAFETY: `elem_ptr` points to an initialized `f32` inside `tile_data`.
                let val = f64::from(unsafe { *elem_ptr });
                idx[k] = step_numerical_val_mode::<CMP, NO_NAN>(node, val);
            }
        }
        let burst_checks = LOCKSTEP_BURST_LEVELS + usize::from(!KNOWN_INTERNAL);
        for _ in 0..burst_checks {
            let ns: [&TreeNode; 16] = core::array::from_fn(|k| {
                // SAFETY: Validated `FlatTree` child indices and leaf self-loops keep `idx[k] < nodes.len()`.
                unsafe { nodes.get_unchecked(idx[k]) }
            });
            let all_leaf = ns[0].flags
                & ns[1].flags
                & ns[2].flags
                & ns[3].flags
                & ns[4].flags
                & ns[5].flags
                & ns[6].flags
                & ns[7].flags
                & ns[8].flags
                & ns[9].flags
                & ns[10].flags
                & ns[11].flags
                & ns[12].flags
                & ns[13].flags
                & ns[14].flags
                & ns[15].flags;
            if (all_leaf & NODE_FLAG_IS_LEAF) != 0 {
                return ns;
            }
            for k in 0..16 {
                let node = ns[k];
                // SAFETY: `FlatTree` enforces `node.feature == 0 < n_cols` on leaves and
                // `node.feature < tree.n_features() <= n_cols` on internal nodes.
                let elem_ptr = unsafe { row_ptrs[k].add(node.feature as usize) };
                // SAFETY: `elem_ptr` points to an initialized `f32` inside `tile_data`.
                let val = f64::from(unsafe { *elem_ptr });
                let next = step_numerical_val_mode::<CMP, NO_NAN>(node, val);
                idx[k] = if node.is_leaf() { idx[k] } else { next };
            }
        }
        core::array::from_fn(|k| {
            // SAFETY: `idx[k] < nodes.len()` and `row_ptrs[k]` covers `n_cols` live `f32`s.
            unsafe {
                finish_f32_1_leaf_node_from_idx_mode::<CMP, NO_NAN>(nodes, idx[k], row_ptrs[k])
            }
        })
    }

    #[inline(always)]
    unsafe fn contiguous_row_ptrs8(base: *const f32, n_cols: usize) -> [*const f32; 8] {
        core::array::from_fn(|lane| {
            // SAFETY: Caller guarantees `base` covers `>= 8 * n_cols` live `f32` elements.
            unsafe { base.add(lane * n_cols) }
        })
    }

    #[inline(always)]
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    unsafe fn eval_1_slot_const<const D: usize, const MIXED_DEF: bool>(
        arr: &FlatArrayTreeF32,
        row: &[f32],
    ) -> usize {
        let mut idx = 1usize;
        for _ in 0..D {
            debug_assert!(idx < ARRAY_TREE_INTERNAL_SLOTS);
            // SAFETY: `idx < 64` at every level `0..D` (`D <= 6`).
            let feat = unsafe { *arr.features.get_unchecked(idx) } as usize;
            // SAFETY: `idx < 64`.
            let thresh = unsafe { *arr.thresholds.get_unchecked(idx) };
            // SAFETY: Caller guarantees every materialized `feat < row.len()`.
            let val = unsafe { *row.get_unchecked(feat) };
            let go_right = if MIXED_DEF {
                // SAFETY: `idx < 64`.
                let dr = unsafe { *arr.def_right_mask.get_unchecked(idx) } != 0;
                if dr { !(val <= thresh) } else { val > thresh }
            } else {
                val > thresh
            };
            idx = (idx << 1) | usize::from(go_right);
        }
        idx & ((1usize << D) - 1)
    }

    #[inline(always)]
    unsafe fn eval_1_slot<const MIXED_DEF: bool>(arr: &FlatArrayTreeF32, row: &[f32]) -> usize {
        // SAFETY: Caller guarantees every materialized `arr.features[1..64] < row.len()`.
        unsafe { eval_1_slot_const::<ARRAY_TREE_MAX_DEPTH, MIXED_DEF>(arr, row) }
    }

    /// Evaluates levels `0..6` via AVX2 [`FlatArrayTreeF32`] across `sub_len <= HYBRID_SUB_TILE`
    /// rows and resolves only the compacted continuing tail (`cont_mask`) into
    /// `tile_vals[..sub_len]` with zero spurious `+0.0` additions (`-0.0` exact).
    ///
    /// # Safety
    /// Caller must guarantee AVX2 is supported, `sub_len <= HYBRID_SUB_TILE`,
    /// `sub_data.len() == sub_len * n_cols`, `8 * n_cols <= i32::MAX as usize`, `nodes` is a
    /// validated fast-numerical [`FlatTree`] with `tree.n_features() <= n_cols`, and
    /// `(arr, cont_nodes, cont_mask)` were populated from `nodes`.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_hybrid_subtile_vals<
        const MIXED_DEF: bool,
        const TAIL_CMP: u8,
        const NO_NAN: bool,
    >(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        nodes: &[TreeNode],
        sub_data: &[f32],
        n_cols: usize,
        sub_len: usize,
        row_offsets: __m256i,
        elem0: __m256i,
        tile_vals: &mut [f64; HYBRID_SUB_TILE],
        tail_rows: &mut [u16; HYBRID_SUB_TILE],
        tail_nodes: &mut [u32; HYBRID_SUB_TILE],
    ) {
        debug_assert!(sub_len <= HYBRID_SUB_TILE);
        const MASK: usize = HYBRID_SUB_TILE - 1;
        let sub_ptr = sub_data.as_ptr();
        let leaves_ptr = arr.leaves.as_ptr();
        let stride8 = 8 * n_cols;
        let mut tail_count = 0usize;
        let mut slots_a = [0u32; 8];
        let mut slots_b = [0u32; 8];

        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr + 16 <= sub_len {
            // SAFETY: `row_off + 16 * n_cols <= sub_data.len()`.
            let base_a = unsafe { sub_ptr.add(row_off) };
            // SAFETY: `row_off + 16 * n_cols <= sub_data.len()`.
            let base_b = unsafe { sub_ptr.add(row_off + stride8) };
            // SAFETY: `base_a` and `base_b` each cover `8 * n_cols <= i32::MAX` elements and
            // feature bounds hold.
            let (la, lb) =
                unsafe { eval_16_leaves::<6, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            store_u32x8(&mut slots_b, lb);

            if !any_cont_u32x8(cont_mask, &slots_a) {
                let la_lo = _mm256_castsi256_si128(la);
                let la_hi = _mm256_extracti128_si256::<1>(la);
                // SAFETY: Every lane in `la_lo` is masked to `0..64`.
                let va_lo = unsafe { gather_f64x4(leaves_ptr, la_lo) };
                // SAFETY: Every lane in `la_hi` is masked to `0..64`.
                let va_hi = unsafe { gather_f64x4(leaves_ptr, la_hi) };
                store_f64x4((&mut tile_vals[lr..lr + 4]).try_into().unwrap(), va_lo);
                store_f64x4((&mut tile_vals[lr + 4..lr + 8]).try_into().unwrap(), va_hi);
            } else {
                for lane in 0..8 {
                    let slot = slots_a[lane] as usize;
                    tile_vals[lr + lane] = arr.leaves[slot];
                    let is_cont = ((cont_mask >> slot) & 1) as usize;
                    tail_rows[tail_count & MASK] = (lr + lane) as u16;
                    tail_nodes[tail_count & MASK] = cont_nodes[slot];
                    tail_count += is_cont;
                }
            }

            if !any_cont_u32x8(cont_mask, &slots_b) {
                let lb_lo = _mm256_castsi256_si128(lb);
                let lb_hi = _mm256_extracti128_si256::<1>(lb);
                // SAFETY: Every lane in `lb_lo` is masked to `0..64`.
                let vb_lo = unsafe { gather_f64x4(leaves_ptr, lb_lo) };
                // SAFETY: Every lane in `lb_hi` is masked to `0..64`.
                let vb_hi = unsafe { gather_f64x4(leaves_ptr, lb_hi) };
                store_f64x4((&mut tile_vals[lr + 8..lr + 12]).try_into().unwrap(), vb_lo);
                store_f64x4(
                    (&mut tile_vals[lr + 12..lr + 16]).try_into().unwrap(),
                    vb_hi,
                );
            } else {
                for lane in 0..8 {
                    let slot = slots_b[lane] as usize;
                    tile_vals[lr + 8 + lane] = arr.leaves[slot];
                    let is_cont = ((cont_mask >> slot) & 1) as usize;
                    tail_rows[tail_count & MASK] = (lr + 8 + lane) as u16;
                    tail_nodes[tail_count & MASK] = cont_nodes[slot];
                    tail_count += is_cont;
                }
            }

            lr += 16;
            row_off += 16 * n_cols;
        }
        if lr + 8 <= sub_len {
            // SAFETY: `row_off + 8 * n_cols <= sub_data.len()`.
            let base = unsafe { sub_ptr.add(row_off) };
            // SAFETY: `base` covers `8 * n_cols <= i32::MAX` elements and feature bounds hold.
            let la = unsafe { eval_8_leaves::<6, MIXED_DEF>(arr, base, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            if !any_cont_u32x8(cont_mask, &slots_a) {
                let la_lo = _mm256_castsi256_si128(la);
                let la_hi = _mm256_extracti128_si256::<1>(la);
                // SAFETY: Every lane in `la_lo` is masked to `0..64`.
                let va_lo = unsafe { gather_f64x4(leaves_ptr, la_lo) };
                // SAFETY: Every lane in `la_hi` is masked to `0..64`.
                let va_hi = unsafe { gather_f64x4(leaves_ptr, la_hi) };
                store_f64x4((&mut tile_vals[lr..lr + 4]).try_into().unwrap(), va_lo);
                store_f64x4((&mut tile_vals[lr + 4..lr + 8]).try_into().unwrap(), va_hi);
            } else {
                for lane in 0..8 {
                    let slot = slots_a[lane] as usize;
                    tile_vals[lr + lane] = arr.leaves[slot];
                    let is_cont = ((cont_mask >> slot) & 1) as usize;
                    tail_rows[tail_count & MASK] = (lr + lane) as u16;
                    tail_nodes[tail_count & MASK] = cont_nodes[slot];
                    tail_count += is_cont;
                }
            }
            lr += 8;
            row_off += stride8;
        }
        while lr < sub_len {
            let row = &sub_data[row_off..row_off + n_cols];
            // SAFETY: Caller guarantees every materialized `arr.features[1..64] < n_cols`.
            let slot = unsafe { eval_1_slot::<MIXED_DEF>(arr, row) };
            tile_vals[lr] = arr.leaves[slot];
            let is_cont = ((cont_mask >> slot) & 1) as usize;
            tail_rows[tail_count & MASK] = lr as u16;
            tail_nodes[tail_count & MASK] = cont_nodes[slot];
            tail_count += is_cont;
            lr += 1;
            row_off += n_cols;
        }

        let mut ti = 0usize;
        while ti + 8 <= tail_count {
            let local_rows: [usize; 8] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 8] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 8] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < sub_len`, so `local_rows[k] * n_cols`
                // is in bounds of `sub_data`.
                unsafe { sub_ptr.add(local_rows[k] * n_cols) }
            });
            // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< nodes.len()`.
            let leaves = unsafe {
                finish_f32_8_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(
                    nodes, node_ids, row_ptrs,
                )
            };
            for k in 0..8 {
                tile_vals[local_rows[k] & MASK] = leaves[k].threshold_or_value;
            }
            ti += 8;
        }
        if ti + 4 <= tail_count {
            let local_rows: [usize; 4] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 4] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 4] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < sub_len`, so `local_rows[k] * n_cols`
                // is in bounds of `sub_data`.
                unsafe { sub_ptr.add(local_rows[k] * n_cols) }
            });
            // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< nodes.len()`.
            let leaves = unsafe {
                finish_f32_4_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(
                    nodes, node_ids, row_ptrs,
                )
            };
            for k in 0..4 {
                tile_vals[local_rows[k] & MASK] = leaves[k].threshold_or_value;
            }
            ti += 4;
        }
        while ti < tail_count {
            let r = tail_rows[ti] as usize;
            // SAFETY: `r < sub_len`, so `r * n_cols` is in bounds of `sub_data`.
            let row_ptr = unsafe { sub_ptr.add(r * n_cols) };
            // SAFETY: `tail_nodes[ti]` is a validated internal node `< nodes.len()`.
            let leaf = unsafe {
                finish_f32_1_leaf_node_from_internal_mode::<TAIL_CMP, NO_NAN>(
                    nodes,
                    tail_nodes[ti] as usize,
                    row_ptr,
                )
            };
            tile_vals[r & MASK] = leaf.threshold_or_value;
            ti += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_hybrid_dense_scalar<
        const MIXED_DEF: bool,
        const TAIL_CMP: u8,
        const NO_NAN: bool,
    >(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        nodes: &[TreeNode],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
    ) {
        let tile_rows = tile_out.len();
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let tile_ptr = tile_data.as_ptr();
        let stride8 = 8 * n_cols;
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));
        let mut slots_a = [0u32; 8];
        let mut slots_b = [0u32; 8];

        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr + 16 <= tile_rows {
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_a = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_b = unsafe { tile_ptr.add(row_off + stride8) };
            // SAFETY: `base_a` and `base_b` each cover `8 * n_cols <= i32::MAX` elements.
            let (la, lb) =
                unsafe { eval_16_leaves::<6, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            store_u32x8(&mut slots_b, lb);

            // SAFETY: `base_a` covers `8 * n_cols` live `f32` elements inside `tile_data`.
            let ptrs_a = unsafe { contiguous_row_ptrs8(base_a, n_cols) };
            let nodes_a: [usize; 8] =
                core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< nodes.len()`.
            let leaves_a = unsafe {
                finish_f32_8_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(nodes, nodes_a, ptrs_a)
            };
            let vals_a = leaves_a.map(|n| n.threshold_or_value);
            add_f64x8_in_place((&mut tile_out[lr..lr + 8]).try_into().unwrap(), &vals_a);

            // SAFETY: `base_b` covers `8 * n_cols` live `f32` elements inside `tile_data`.
            let ptrs_b = unsafe { contiguous_row_ptrs8(base_b, n_cols) };
            let nodes_b: [usize; 8] =
                core::array::from_fn(|k| cont_nodes[slots_b[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< nodes.len()`.
            let leaves_b = unsafe {
                finish_f32_8_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(nodes, nodes_b, ptrs_b)
            };
            let vals_b = leaves_b.map(|n| n.threshold_or_value);
            add_f64x8_in_place(
                (&mut tile_out[lr + 8..lr + 16]).try_into().unwrap(),
                &vals_b,
            );

            lr += 16;
            row_off += 16 * n_cols;
        }
        if lr + 8 <= tile_rows {
            // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
            let base = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `base` covers `8 * n_cols <= i32::MAX` elements.
            let la = unsafe { eval_8_leaves::<6, MIXED_DEF>(arr, base, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            // SAFETY: `base` covers `8 * n_cols` live `f32` elements inside `tile_data`.
            let ptrs = unsafe { contiguous_row_ptrs8(base, n_cols) };
            let node_ids: [usize; 8] =
                core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< nodes.len()`.
            let leaves = unsafe {
                finish_f32_8_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(nodes, node_ids, ptrs)
            };
            let vals = leaves.map(|n| n.threshold_or_value);
            add_f64x8_in_place((&mut tile_out[lr..lr + 8]).try_into().unwrap(), &vals);
            lr += 8;
            row_off += stride8;
        }
        while lr < tile_rows {
            let row = &tile_data[row_off..row_off + n_cols];
            // SAFETY: Caller guarantees every materialized `arr.features[1..64] < n_cols`.
            let slot = unsafe { eval_1_slot::<MIXED_DEF>(arr, row) };
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< nodes.len()`.
            let leaf = unsafe {
                finish_f32_1_leaf_node_from_internal_mode::<TAIL_CMP, NO_NAN>(
                    nodes,
                    cont_nodes[slot] as usize,
                    row.as_ptr(),
                )
            };
            tile_out[lr] += leaf.threshold_or_value;
            lr += 1;
            row_off += n_cols;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_hybrid_mostly_dense_scalar<
        const MIXED_DEF: bool,
        const TAIL_CMP: u8,
        const NO_NAN: bool,
    >(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        nodes: &[TreeNode],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
    ) {
        let tile_rows = tile_out.len();
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let tile_ptr = tile_data.as_ptr();
        let leaves_ptr = arr.leaves.as_ptr();
        let stride8 = 8 * n_cols;
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));
        let mut slots_a = [0u32; 8];
        let mut slots_b = [0u32; 8];

        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr + 16 <= tile_rows {
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_a = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_b = unsafe { tile_ptr.add(row_off + stride8) };
            // SAFETY: `base_a` and `base_b` each cover `8 * n_cols <= i32::MAX` elements.
            let (la, lb) =
                unsafe { eval_16_leaves::<6, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            store_u32x8(&mut slots_b, lb);

            if !any_cont_u32x8(cont_mask, &slots_a) {
                let la_lo = _mm256_castsi256_si128(la);
                let la_hi = _mm256_extracti128_si256::<1>(la);
                // SAFETY: Every lane in `la_lo` is masked to `0..64`.
                let va_lo = unsafe { gather_f64x4(leaves_ptr, la_lo) };
                // SAFETY: Every lane in `la_hi` is masked to `0..64`.
                let va_hi = unsafe { gather_f64x4(leaves_ptr, la_hi) };
                add_store_f64x4((&mut tile_out[lr..lr + 4]).try_into().unwrap(), va_lo);
                add_store_f64x4((&mut tile_out[lr + 4..lr + 8]).try_into().unwrap(), va_hi);
            } else {
                // SAFETY: `base_a` covers `8 * n_cols` live `f32` elements inside `tile_data`.
                let ptrs_a = unsafe { contiguous_row_ptrs8(base_a, n_cols) };
                let nodes_a: [usize; 8] =
                    core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
                // SAFETY: Every `cont_nodes[0..64]` is a validated leaf or internal node `< nodes.len()`.
                let leaves_a = unsafe {
                    finish_f32_8_leaf_nodes_rows_mode::<TAIL_CMP, false, NO_NAN>(
                        nodes, nodes_a, ptrs_a,
                    )
                };
                let vals_a = leaves_a.map(|n| n.threshold_or_value);
                add_f64x8_in_place((&mut tile_out[lr..lr + 8]).try_into().unwrap(), &vals_a);
            }

            if !any_cont_u32x8(cont_mask, &slots_b) {
                let lb_lo = _mm256_castsi256_si128(lb);
                let lb_hi = _mm256_extracti128_si256::<1>(lb);
                // SAFETY: Every lane in `lb_lo` is masked to `0..64`.
                let vb_lo = unsafe { gather_f64x4(leaves_ptr, lb_lo) };
                // SAFETY: Every lane in `lb_hi` is masked to `0..64`.
                let vb_hi = unsafe { gather_f64x4(leaves_ptr, lb_hi) };
                add_store_f64x4((&mut tile_out[lr + 8..lr + 12]).try_into().unwrap(), vb_lo);
                add_store_f64x4((&mut tile_out[lr + 12..lr + 16]).try_into().unwrap(), vb_hi);
            } else {
                // SAFETY: `base_b` covers `8 * n_cols` live `f32` elements inside `tile_data`.
                let ptrs_b = unsafe { contiguous_row_ptrs8(base_b, n_cols) };
                let nodes_b: [usize; 8] =
                    core::array::from_fn(|k| cont_nodes[slots_b[k] as usize] as usize);
                // SAFETY: Every `cont_nodes[0..64]` is a validated leaf or internal node `< nodes.len()`.
                let leaves_b = unsafe {
                    finish_f32_8_leaf_nodes_rows_mode::<TAIL_CMP, false, NO_NAN>(
                        nodes, nodes_b, ptrs_b,
                    )
                };
                let vals_b = leaves_b.map(|n| n.threshold_or_value);
                add_f64x8_in_place(
                    (&mut tile_out[lr + 8..lr + 16]).try_into().unwrap(),
                    &vals_b,
                );
            }

            lr += 16;
            row_off += 16 * n_cols;
        }
        if lr + 8 <= tile_rows {
            // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
            let base = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `base` covers `8 * n_cols <= i32::MAX` elements.
            let la = unsafe { eval_8_leaves::<6, MIXED_DEF>(arr, base, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            if !any_cont_u32x8(cont_mask, &slots_a) {
                let la_lo = _mm256_castsi256_si128(la);
                let la_hi = _mm256_extracti128_si256::<1>(la);
                // SAFETY: Every lane in `la_lo` is masked to `0..64`.
                let va_lo = unsafe { gather_f64x4(leaves_ptr, la_lo) };
                // SAFETY: Every lane in `la_hi` is masked to `0..64`.
                let va_hi = unsafe { gather_f64x4(leaves_ptr, la_hi) };
                add_store_f64x4((&mut tile_out[lr..lr + 4]).try_into().unwrap(), va_lo);
                add_store_f64x4((&mut tile_out[lr + 4..lr + 8]).try_into().unwrap(), va_hi);
            } else {
                // SAFETY: `base` covers `8 * n_cols` live `f32` elements inside `tile_data`.
                let ptrs = unsafe { contiguous_row_ptrs8(base, n_cols) };
                let node_ids: [usize; 8] =
                    core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
                // SAFETY: Every `cont_nodes[0..64]` is a validated leaf or internal node `< nodes.len()`.
                let leaves = unsafe {
                    finish_f32_8_leaf_nodes_rows_mode::<TAIL_CMP, false, NO_NAN>(
                        nodes, node_ids, ptrs,
                    )
                };
                let vals = leaves.map(|n| n.threshold_or_value);
                add_f64x8_in_place((&mut tile_out[lr..lr + 8]).try_into().unwrap(), &vals);
            }
            lr += 8;
            row_off += stride8;
        }
        while lr < tile_rows {
            let row = &tile_data[row_off..row_off + n_cols];
            // SAFETY: Caller guarantees every materialized `arr.features[1..64] < n_cols`.
            let slot = unsafe { eval_1_slot::<MIXED_DEF>(arr, row) };
            let val = if ((cont_mask >> slot) & 1) == 0 {
                arr.leaves[slot]
            } else {
                // SAFETY: Set bit of `cont_mask` guarantees `cont_nodes[slot]` is internal `< nodes.len()`.
                let leaf = unsafe {
                    finish_f32_1_leaf_node_from_internal_mode::<TAIL_CMP, NO_NAN>(
                        nodes,
                        cont_nodes[slot] as usize,
                        row.as_ptr(),
                    )
                };
                leaf.threshold_or_value
            };
            tile_out[lr] += val;
            lr += 1;
            row_off += n_cols;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_hybrid_sparse_scalar<
        const MIXED_DEF: bool,
        const TAIL_CMP: u8,
        const NO_NAN: bool,
    >(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        nodes: &[TreeNode],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        tile_vals: &mut [f64; HYBRID_SUB_TILE],
        tail_rows: &mut [u16; HYBRID_SUB_TILE],
        tail_nodes: &mut [u32; HYBRID_SUB_TILE],
    ) {
        let tile_rows = tile_out.len();
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));

        let mut sub_off = 0usize;
        while sub_off < tile_rows {
            let sub_len = (tile_rows - sub_off).min(HYBRID_SUB_TILE);
            let sub_data = &tile_data[sub_off * n_cols..(sub_off + sub_len) * n_cols];
            // SAFETY: `sub_len <= HYBRID_SUB_TILE`, `sub_data.len() == sub_len * n_cols`, and
            // caller guarantees AVX2 support and validated tree/feature bounds.
            unsafe {
                eval_hybrid_subtile_vals::<MIXED_DEF, TAIL_CMP, NO_NAN>(
                    arr,
                    cont_nodes,
                    cont_mask,
                    nodes,
                    sub_data,
                    n_cols,
                    sub_len,
                    row_offsets,
                    elem0,
                    tile_vals,
                    tail_rows,
                    tail_nodes,
                );
            }
            for (dst, &val) in tile_out[sub_off..sub_off + sub_len]
                .iter_mut()
                .zip(&tile_vals[..sub_len])
            {
                *dst += val;
            }
            sub_off += sub_len;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_hybrid_dense_multi<const MIXED_DEF: bool, const TAIL_CMP: u8>(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        nodes: &[TreeNode],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
        out_idx: usize,
    ) {
        let tile_rows = tile_out.len() / num_outputs;
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let tile_ptr = tile_data.as_ptr();
        let stride8 = 8 * n_cols;
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));
        let mut slots_a = [0u32; 8];
        let mut slots_b = [0u32; 8];

        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr + 16 <= tile_rows {
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_a = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_b = unsafe { tile_ptr.add(row_off + stride8) };
            // SAFETY: `base_a` and `base_b` each cover `8 * n_cols <= i32::MAX` elements.
            let (la, lb) =
                unsafe { eval_16_leaves::<6, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            store_u32x8(&mut slots_b, lb);

            // SAFETY: `base_a` covers `8 * n_cols` live `f32` elements inside `tile_data`.
            let ptrs_a = unsafe { contiguous_row_ptrs8(base_a, n_cols) };
            let nodes_a: [usize; 8] =
                core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< nodes.len()`.
            let leaves_a =
                unsafe { finish_f32_8_leaf_nodes_rows::<TAIL_CMP, true>(nodes, nodes_a, ptrs_a) };
            for (row_out, leaf) in tile_out[lr * num_outputs..(lr + 8) * num_outputs]
                .chunks_exact_mut(num_outputs)
                .zip(leaves_a)
            {
                row_out[out_idx] += leaf.threshold_or_value;
            }

            // SAFETY: `base_b` covers `8 * n_cols` live `f32` elements inside `tile_data`.
            let ptrs_b = unsafe { contiguous_row_ptrs8(base_b, n_cols) };
            let nodes_b: [usize; 8] =
                core::array::from_fn(|k| cont_nodes[slots_b[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< nodes.len()`.
            let leaves_b =
                unsafe { finish_f32_8_leaf_nodes_rows::<TAIL_CMP, true>(nodes, nodes_b, ptrs_b) };
            for (row_out, leaf) in tile_out[(lr + 8) * num_outputs..(lr + 16) * num_outputs]
                .chunks_exact_mut(num_outputs)
                .zip(leaves_b)
            {
                row_out[out_idx] += leaf.threshold_or_value;
            }

            lr += 16;
            row_off += 16 * n_cols;
        }
        if lr + 8 <= tile_rows {
            // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
            let base = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `base` covers `8 * n_cols <= i32::MAX` elements.
            let la = unsafe { eval_8_leaves::<6, MIXED_DEF>(arr, base, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            // SAFETY: `base` covers `8 * n_cols` live `f32` elements inside `tile_data`.
            let ptrs = unsafe { contiguous_row_ptrs8(base, n_cols) };
            let node_ids: [usize; 8] =
                core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< nodes.len()`.
            let leaves =
                unsafe { finish_f32_8_leaf_nodes_rows::<TAIL_CMP, true>(nodes, node_ids, ptrs) };
            for (row_out, leaf) in tile_out[lr * num_outputs..(lr + 8) * num_outputs]
                .chunks_exact_mut(num_outputs)
                .zip(leaves)
            {
                row_out[out_idx] += leaf.threshold_or_value;
            }
            lr += 8;
            row_off += stride8;
        }
        while lr < tile_rows {
            let row = &tile_data[row_off..row_off + n_cols];
            // SAFETY: Caller guarantees every materialized `arr.features[1..64] < n_cols`.
            let slot = unsafe { eval_1_slot::<MIXED_DEF>(arr, row) };
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< nodes.len()`.
            let leaf = unsafe {
                finish_f32_1_leaf_node_from_internal::<TAIL_CMP>(
                    nodes,
                    cont_nodes[slot] as usize,
                    row.as_ptr(),
                )
            };
            tile_out[lr * num_outputs + out_idx] += leaf.threshold_or_value;
            lr += 1;
            row_off += n_cols;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_hybrid_mostly_dense_multi<const MIXED_DEF: bool, const TAIL_CMP: u8>(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        nodes: &[TreeNode],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
        out_idx: usize,
    ) {
        let tile_rows = tile_out.len() / num_outputs;
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let tile_ptr = tile_data.as_ptr();
        let stride8 = 8 * n_cols;
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));
        let mut slots_a = [0u32; 8];
        let mut slots_b = [0u32; 8];

        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr + 16 <= tile_rows {
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_a = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_b = unsafe { tile_ptr.add(row_off + stride8) };
            // SAFETY: `base_a` and `base_b` each cover `8 * n_cols <= i32::MAX` elements.
            let (la, lb) =
                unsafe { eval_16_leaves::<6, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            store_u32x8(&mut slots_b, lb);

            if !any_cont_u32x8(cont_mask, &slots_a) {
                for (row_out, &slot) in tile_out[lr * num_outputs..(lr + 8) * num_outputs]
                    .chunks_exact_mut(num_outputs)
                    .zip(&slots_a)
                {
                    row_out[out_idx] += arr.leaves[slot as usize];
                }
            } else {
                // SAFETY: `base_a` covers `8 * n_cols` live `f32` elements inside `tile_data`.
                let ptrs_a = unsafe { contiguous_row_ptrs8(base_a, n_cols) };
                let nodes_a: [usize; 8] =
                    core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
                // SAFETY: Every `cont_nodes[0..64]` is a validated leaf or internal node `< nodes.len()`.
                let leaves_a = unsafe {
                    finish_f32_8_leaf_nodes_rows::<TAIL_CMP, false>(nodes, nodes_a, ptrs_a)
                };
                for (row_out, leaf) in tile_out[lr * num_outputs..(lr + 8) * num_outputs]
                    .chunks_exact_mut(num_outputs)
                    .zip(leaves_a)
                {
                    row_out[out_idx] += leaf.threshold_or_value;
                }
            }

            if !any_cont_u32x8(cont_mask, &slots_b) {
                for (row_out, &slot) in tile_out[(lr + 8) * num_outputs..(lr + 16) * num_outputs]
                    .chunks_exact_mut(num_outputs)
                    .zip(&slots_b)
                {
                    row_out[out_idx] += arr.leaves[slot as usize];
                }
            } else {
                // SAFETY: `base_b` covers `8 * n_cols` live `f32` elements inside `tile_data`.
                let ptrs_b = unsafe { contiguous_row_ptrs8(base_b, n_cols) };
                let nodes_b: [usize; 8] =
                    core::array::from_fn(|k| cont_nodes[slots_b[k] as usize] as usize);
                // SAFETY: Every `cont_nodes[0..64]` is a validated leaf or internal node `< nodes.len()`.
                let leaves_b = unsafe {
                    finish_f32_8_leaf_nodes_rows::<TAIL_CMP, false>(nodes, nodes_b, ptrs_b)
                };
                for (row_out, leaf) in tile_out[(lr + 8) * num_outputs..(lr + 16) * num_outputs]
                    .chunks_exact_mut(num_outputs)
                    .zip(leaves_b)
                {
                    row_out[out_idx] += leaf.threshold_or_value;
                }
            }

            lr += 16;
            row_off += 16 * n_cols;
        }
        if lr + 8 <= tile_rows {
            // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
            let base = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `base` covers `8 * n_cols <= i32::MAX` elements.
            let la = unsafe { eval_8_leaves::<6, MIXED_DEF>(arr, base, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            if !any_cont_u32x8(cont_mask, &slots_a) {
                for (row_out, &slot) in tile_out[lr * num_outputs..(lr + 8) * num_outputs]
                    .chunks_exact_mut(num_outputs)
                    .zip(&slots_a)
                {
                    row_out[out_idx] += arr.leaves[slot as usize];
                }
            } else {
                // SAFETY: `base` covers `8 * n_cols` live `f32` elements inside `tile_data`.
                let ptrs = unsafe { contiguous_row_ptrs8(base, n_cols) };
                let node_ids: [usize; 8] =
                    core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
                // SAFETY: Every `cont_nodes[0..64]` is a validated leaf or internal node `< nodes.len()`.
                let leaves = unsafe {
                    finish_f32_8_leaf_nodes_rows::<TAIL_CMP, false>(nodes, node_ids, ptrs)
                };
                for (row_out, leaf) in tile_out[lr * num_outputs..(lr + 8) * num_outputs]
                    .chunks_exact_mut(num_outputs)
                    .zip(leaves)
                {
                    row_out[out_idx] += leaf.threshold_or_value;
                }
            }
            lr += 8;
            row_off += stride8;
        }
        while lr < tile_rows {
            let row = &tile_data[row_off..row_off + n_cols];
            // SAFETY: Caller guarantees every materialized `arr.features[1..64] < n_cols`.
            let slot = unsafe { eval_1_slot::<MIXED_DEF>(arr, row) };
            let val = if ((cont_mask >> slot) & 1) == 0 {
                arr.leaves[slot]
            } else {
                // SAFETY: Set bit of `cont_mask` guarantees `cont_nodes[slot]` is internal `< nodes.len()`.
                let leaf = unsafe {
                    finish_f32_1_leaf_node_from_internal::<TAIL_CMP>(
                        nodes,
                        cont_nodes[slot] as usize,
                        row.as_ptr(),
                    )
                };
                leaf.threshold_or_value
            };
            tile_out[lr * num_outputs + out_idx] += val;
            lr += 1;
            row_off += n_cols;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_hybrid_sparse_multi<const MIXED_DEF: bool, const TAIL_CMP: u8>(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        nodes: &[TreeNode],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
        out_idx: usize,
        tile_vals: &mut [f64; HYBRID_SUB_TILE],
        tail_rows: &mut [u16; HYBRID_SUB_TILE],
        tail_nodes: &mut [u32; HYBRID_SUB_TILE],
    ) {
        let tile_rows = tile_out.len() / num_outputs;
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));

        let mut sub_off = 0usize;
        while sub_off < tile_rows {
            let sub_len = (tile_rows - sub_off).min(HYBRID_SUB_TILE);
            let sub_data = &tile_data[sub_off * n_cols..(sub_off + sub_len) * n_cols];
            // SAFETY: `sub_len <= HYBRID_SUB_TILE`, `sub_data.len() == sub_len * n_cols`, and
            // caller guarantees AVX2 support and validated tree/feature bounds.
            unsafe {
                eval_hybrid_subtile_vals::<MIXED_DEF, TAIL_CMP, false>(
                    arr,
                    cont_nodes,
                    cont_mask,
                    nodes,
                    sub_data,
                    n_cols,
                    sub_len,
                    row_offsets,
                    elem0,
                    tile_vals,
                    tail_rows,
                    tail_nodes,
                );
            }
            for (row_out, &val) in tile_out
                [sub_off * num_outputs..(sub_off + sub_len) * num_outputs]
                .chunks_exact_mut(num_outputs)
                .zip(&tile_vals[..sub_len])
            {
                row_out[out_idx] += val;
            }
            sub_off += sub_len;
        }
    }

    type HybridDenseScalarF32Fn = unsafe fn(
        &FlatArrayTreeF32,
        &[u32; ARRAY_TREE_MAX_LEAVES],
        &[TreeNode],
        &[f32],
        usize,
        usize,
        &mut [f64],
    );
    type HybridMostlyDenseScalarF32Fn = unsafe fn(
        &FlatArrayTreeF32,
        &[u32; ARRAY_TREE_MAX_LEAVES],
        u64,
        &[TreeNode],
        &[f32],
        usize,
        usize,
        &mut [f64],
    );
    type HybridSparseScalarF32Fn = unsafe fn(
        &FlatArrayTreeF32,
        &[u32; ARRAY_TREE_MAX_LEAVES],
        u64,
        &[TreeNode],
        &[f32],
        usize,
        usize,
        &mut [f64],
        &mut [f64; HYBRID_SUB_TILE],
        &mut [u16; HYBRID_SUB_TILE],
        &mut [u32; HYBRID_SUB_TILE],
    );

    /// Compact 16-byte inference node for deep `d > 6` `f32` trees (4 nodes per 64B cache line,
    /// half the working set of `32B TreeNode`), encoding exact `0`-ULP narrowed `f32 <=` thresholds
    /// on internal nodes and exact `f64` leaf values (or `u32` leaf IDs in leaf-matrix mode) on
    /// leaves with self-looping leaf indices (`u16` supports up to `65,536` node indices).
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    pub(in crate::tree) struct CompactNodeF32 {
        /// Leaf: `leaf_value.to_bits()` (prediction) or `u64::from(leaf_id)` (leaf-matrix).
        /// Internal: `u64::from(narrowed_le_f32.to_bits())`.
        pub(in crate::tree) payload: u64,
        /// Left child index (internal) or self index (leaf).
        pub(in crate::tree) left: u16,
        /// Right child index (internal) or self index (leaf).
        pub(in crate::tree) right: u16,
        /// Feature index (internal) or `0` (leaf).
        pub(in crate::tree) feature: u16,
        /// Bit 0: `IS_LEAF`, Bit 1: `DEFAULT_RIGHT`.
        pub(in crate::tree) flags: u8,
        _pad: u8,
    }

    pub(in crate::tree) const COMPACT_FLAG_IS_LEAF: u8 = 0x01;
    const COMPACT_FLAG_DEF_RIGHT: u8 = 0x02;

    const _: () = {
        assert!(core::mem::size_of::<CompactNodeF32>() == 16);
        assert!(core::mem::align_of::<CompactNodeF32>() == 16);
    };

    /// Maximum tree node count eligible for zero-allocation stack [`CompactNodeF32`] compaction
    /// (`16_384 * 16B = 256 KiB` isolated in `#[inline(never)]` on native; `512` under Miri),
    /// covering deep `d <= 16` RF/ET trees (`~8k-16k` nodes) at half the L2/DTLB footprint of
    /// `32B TreeNode`.
    #[cfg(not(miri))]
    pub(in crate::tree) const COMPACT_DEEP_MAX_NODES: usize = 16_384;
    #[cfg(miri)]
    pub(in crate::tree) const COMPACT_DEEP_MAX_NODES: usize = 512;

    /// Minimum tile row count at which linear [`CompactNodeF32`] compaction (`O(nodes.len())`)
    /// amortizes over `32B TreeNode` pointer chasing on the `d > 6` tail: `(n_nodes >> 3)`
    /// clamped to `256..=1024` on native (`16` under Miri), so `>= 256`-row chunks on `d <= 12`
    /// GBDT trees and `1,024`-row tiles on `d <= 16` forests compact once into L2 while micro-
    /// batches (`B <= 64`) and small parallel slices stream `TreeNode` directly.
    #[inline(always)]
    pub(in crate::tree) const fn compact_deep_min_rows(n_nodes: usize) -> usize {
        #[cfg(miri)]
        {
            let _ = n_nodes;
            16
        }
        #[cfg(not(miri))]
        {
            let raw = n_nodes >> 3;
            if raw < 256 {
                256
            } else if raw > 1024 {
                1024
            } else {
                raw
            }
        }
    }

    #[inline(always)]
    fn build_compact_nodes_impl<const CMP: u8, const LEAF_IDS: bool>(
        nodes: &[TreeNode],
        buf: &mut [MaybeUninit<CompactNodeF32>; COMPACT_DEEP_MAX_NODES],
    ) {
        debug_assert!(nodes.len() <= COMPACT_DEEP_MAX_NODES);
        for (i, node) in nodes.iter().enumerate() {
            let is_leaf = node.is_leaf();
            debug_assert!(!is_leaf || (node.feature == 0 && !node.is_strict_lt()));
            let raw_thresh = narrow_threshold_f64_to_f32_le_const::<CMP>(
                node.threshold_or_value,
                node.is_strict_lt(),
            );
            let payload = if is_leaf {
                if LEAF_IDS {
                    u64::from(node.right_child_or_leaf_id)
                } else {
                    node.threshold_or_value.to_bits()
                }
            } else {
                u64::from(raw_thresh.to_bits())
            };
            let left = if is_leaf {
                i as u16
            } else {
                node.left_child as u16
            };
            let right = if is_leaf {
                i as u16
            } else {
                node.right_child_or_leaf_id as u16
            };
            let flags = u8::from(is_leaf) | (u8::from((!is_leaf) & (!node.default_left())) << 1);
            // SAFETY: `i < nodes.len() <= COMPACT_DEEP_MAX_NODES == buf.len()`.
            unsafe {
                buf.get_unchecked_mut(i).write(CompactNodeF32 {
                    payload,
                    left,
                    right,
                    feature: node.feature as u16,
                    flags,
                    _pad: 0,
                });
            }
        }
    }

    #[inline(always)]
    pub(in crate::tree) fn build_compact_nodes<const CMP: u8>(
        nodes: &[TreeNode],
        buf: &mut [MaybeUninit<CompactNodeF32>; COMPACT_DEEP_MAX_NODES],
    ) {
        build_compact_nodes_impl::<CMP, false>(nodes, buf);
    }

    #[inline(always)]
    pub(in crate::tree) fn build_compact_leaf_id_nodes<const CMP: u8>(
        nodes: &[TreeNode],
        buf: &mut [MaybeUninit<CompactNodeF32>; COMPACT_DEEP_MAX_NODES],
    ) {
        build_compact_nodes_impl::<CMP, true>(nodes, buf);
    }

    #[inline(always)]
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub(in crate::tree) fn step_compact_f32<const NO_NAN: bool>(
        node: &CompactNodeF32,
        val: f32,
    ) -> usize {
        let thresh = f32::from_bits(node.payload as u32);
        let go_right = if NO_NAN {
            val > thresh
        } else if (node.flags & COMPACT_FLAG_DEF_RIGHT) != 0 {
            !(val <= thresh)
        } else {
            val > thresh
        };
        if go_right {
            node.right as usize
        } else {
            node.left as usize
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn finish_compact_1_payload<const NO_NAN: bool>(
        compact: &[CompactNodeF32],
        mut idx: usize,
        row_ptr: *const f32,
    ) -> u64 {
        loop {
            debug_assert!(idx < compact.len());
            // SAFETY: Validated `FlatTree` child indices and self-loops preserve `idx < compact.len()`.
            let node = unsafe { compact.get_unchecked(idx) };
            if (node.flags & COMPACT_FLAG_IS_LEAF) != 0 {
                return node.payload;
            }
            // SAFETY: `node.feature < tree.n_features() <= n_cols` within `row_ptr`.
            let elem_ptr = unsafe { row_ptr.add(node.feature as usize) };
            // SAFETY: `elem_ptr` points to a live initialized `f32` inside `tile_data`.
            let val = unsafe { *elem_ptr };
            idx = step_compact_f32::<NO_NAN>(node, val);
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn finish_compact_1_row<const NO_NAN: bool>(
        compact: &[CompactNodeF32],
        idx: usize,
        row_ptr: *const f32,
    ) -> f64 {
        // SAFETY: Caller upholds `finish_compact_1_payload` bounds and `f64` leaf payload encoding.
        f64::from_bits(unsafe { finish_compact_1_payload::<NO_NAN>(compact, idx, row_ptr) })
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn finish_compact_1_leaf_id<const NO_NAN: bool>(
        compact: &[CompactNodeF32],
        idx: usize,
        row_ptr: *const f32,
    ) -> u32 {
        // SAFETY: Caller upholds `finish_compact_1_payload` bounds and `u32` leaf-ID encoding.
        (unsafe { finish_compact_1_payload::<NO_NAN>(compact, idx, row_ptr) }) as u32
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn finish_compact_4_payloads<const NO_NAN: bool, const KNOWN_INTERNAL: bool>(
        compact: &[CompactNodeF32],
        mut idx: [usize; 4],
        row_ptrs: [*const f32; 4],
    ) -> [u64; 4] {
        if KNOWN_INTERNAL {
            for k in 0..4 {
                // SAFETY: Caller guarantees `idx[k] < compact.len()`.
                let node = unsafe { compact.get_unchecked(idx[k]) };
                // SAFETY: `node.feature < n_cols`.
                let elem_ptr = unsafe { row_ptrs[k].add(node.feature as usize) };
                // SAFETY: `elem_ptr` points to a live initialized `f32` inside `tile_data`.
                let val = unsafe { *elem_ptr };
                idx[k] = step_compact_f32::<NO_NAN>(node, val);
            }
        }
        let burst_checks = LOCKSTEP_BURST_LEVELS + usize::from(!KNOWN_INTERNAL);
        for _ in 0..burst_checks {
            let ns: [&CompactNodeF32; 4] = core::array::from_fn(|k| {
                // SAFETY: Validated child indices and leaf self-loops keep `idx[k] < compact.len()`.
                unsafe { compact.get_unchecked(idx[k]) }
            });
            let all_leaf = ns[0].flags & ns[1].flags & ns[2].flags & ns[3].flags;
            if (all_leaf & COMPACT_FLAG_IS_LEAF) != 0 {
                return [ns[0].payload, ns[1].payload, ns[2].payload, ns[3].payload];
            }
            for k in 0..4 {
                let node = ns[k];
                // SAFETY: `node.feature == 0` on leaves and `< n_cols` on internal nodes.
                let elem_ptr = unsafe { row_ptrs[k].add(node.feature as usize) };
                // SAFETY: `elem_ptr` points to a live initialized `f32` inside `tile_data`.
                let val = unsafe { *elem_ptr };
                // Leaves self-loop (`left == right == idx[k]`), avoiding per-lane `is_leaf` selects.
                idx[k] = step_compact_f32::<NO_NAN>(node, val);
            }
        }
        core::array::from_fn(|k| {
            // SAFETY: `idx[k] < compact.len()` and `row_ptrs[k]` covers `n_cols` live `f32`s.
            unsafe { finish_compact_1_payload::<NO_NAN>(compact, idx[k], row_ptrs[k]) }
        })
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn finish_compact_4_rows<const NO_NAN: bool, const KNOWN_INTERNAL: bool>(
        compact: &[CompactNodeF32],
        idx: [usize; 4],
        row_ptrs: [*const f32; 4],
    ) -> [f64; 4] {
        // SAFETY: Caller upholds `finish_compact_4_payloads` contract and `f64` leaf payload encoding.
        let raw =
            unsafe { finish_compact_4_payloads::<NO_NAN, KNOWN_INTERNAL>(compact, idx, row_ptrs) };
        raw.map(f64::from_bits)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn finish_compact_4_leaf_ids<const NO_NAN: bool, const KNOWN_INTERNAL: bool>(
        compact: &[CompactNodeF32],
        idx: [usize; 4],
        row_ptrs: [*const f32; 4],
    ) -> [u32; 4] {
        // SAFETY: Caller upholds `finish_compact_4_payloads` contract and `u32` leaf-ID encoding.
        let raw =
            unsafe { finish_compact_4_payloads::<NO_NAN, KNOWN_INTERNAL>(compact, idx, row_ptrs) };
        raw.map(|b| b as u32)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn finish_compact_8_payloads<const NO_NAN: bool, const KNOWN_INTERNAL: bool>(
        compact: &[CompactNodeF32],
        mut idx: [usize; 8],
        row_ptrs: [*const f32; 8],
    ) -> [u64; 8] {
        if KNOWN_INTERNAL {
            for k in 0..8 {
                // SAFETY: Caller guarantees `idx[k] < compact.len()`.
                let node = unsafe { compact.get_unchecked(idx[k]) };
                // SAFETY: `node.feature < n_cols`.
                let elem_ptr = unsafe { row_ptrs[k].add(node.feature as usize) };
                // SAFETY: `elem_ptr` points to a live initialized `f32` inside `tile_data`.
                let val = unsafe { *elem_ptr };
                idx[k] = step_compact_f32::<NO_NAN>(node, val);
            }
        }
        let burst_checks = LOCKSTEP_BURST_LEVELS + usize::from(!KNOWN_INTERNAL);
        for _ in 0..burst_checks {
            let ns: [&CompactNodeF32; 8] = core::array::from_fn(|k| {
                // SAFETY: Validated child indices and leaf self-loops keep `idx[k] < compact.len()`.
                unsafe { compact.get_unchecked(idx[k]) }
            });
            let all_leaf = ns[0].flags
                & ns[1].flags
                & ns[2].flags
                & ns[3].flags
                & ns[4].flags
                & ns[5].flags
                & ns[6].flags
                & ns[7].flags;
            if (all_leaf & COMPACT_FLAG_IS_LEAF) != 0 {
                return core::array::from_fn(|k| ns[k].payload);
            }
            for k in 0..8 {
                let node = ns[k];
                // SAFETY: `node.feature == 0` on leaves and `< n_cols` on internal nodes.
                let elem_ptr = unsafe { row_ptrs[k].add(node.feature as usize) };
                // SAFETY: `elem_ptr` points to a live initialized `f32` inside `tile_data`.
                let val = unsafe { *elem_ptr };
                // Leaves self-loop (`left == right == idx[k]`), avoiding per-lane `is_leaf` selects.
                idx[k] = step_compact_f32::<NO_NAN>(node, val);
            }
        }
        core::array::from_fn(|k| {
            // SAFETY: `idx[k] < compact.len()` and `row_ptrs[k]` covers `n_cols` live `f32`s.
            unsafe { finish_compact_1_payload::<NO_NAN>(compact, idx[k], row_ptrs[k]) }
        })
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn finish_compact_8_rows<const NO_NAN: bool, const KNOWN_INTERNAL: bool>(
        compact: &[CompactNodeF32],
        idx: [usize; 8],
        row_ptrs: [*const f32; 8],
    ) -> [f64; 8] {
        // SAFETY: Caller upholds `finish_compact_8_payloads` contract and `f64` leaf payload encoding.
        let raw =
            unsafe { finish_compact_8_payloads::<NO_NAN, KNOWN_INTERNAL>(compact, idx, row_ptrs) };
        raw.map(f64::from_bits)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn finish_compact_8_leaf_ids<const NO_NAN: bool, const KNOWN_INTERNAL: bool>(
        compact: &[CompactNodeF32],
        idx: [usize; 8],
        row_ptrs: [*const f32; 8],
    ) -> [u32; 8] {
        // SAFETY: Caller upholds `finish_compact_8_payloads` contract and `u32` leaf-ID encoding.
        let raw =
            unsafe { finish_compact_8_payloads::<NO_NAN, KNOWN_INTERNAL>(compact, idx, row_ptrs) };
        raw.map(|b| b as u32)
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_hybrid_dense_compact_scalar<const MIXED_DEF: bool, const NO_NAN: bool>(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        compact: &[CompactNodeF32],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
    ) {
        let tile_rows = tile_out.len();
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let tile_ptr = tile_data.as_ptr();
        let stride8 = 8 * n_cols;
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));
        let mut slots_a = [0u32; 8];
        let mut slots_b = [0u32; 8];

        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr + 16 <= tile_rows {
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_a = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_b = unsafe { tile_ptr.add(row_off + stride8) };
            // SAFETY: `base_a` and `base_b` each cover `8 * n_cols <= i32::MAX` elements.
            let (la, lb) =
                unsafe { eval_16_leaves::<6, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            store_u32x8(&mut slots_b, lb);

            // SAFETY: `base_a` covers `8 * n_cols` live `f32` elements inside `tile_data`.
            let ptrs_a = unsafe { contiguous_row_ptrs8(base_a, n_cols) };
            let nodes_a: [usize; 8] =
                core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< compact.len()`.
            let vals_a = unsafe { finish_compact_8_rows::<NO_NAN, true>(compact, nodes_a, ptrs_a) };
            add_f64x8_in_place((&mut tile_out[lr..lr + 8]).try_into().unwrap(), &vals_a);

            // SAFETY: `base_b` covers `8 * n_cols` live `f32` elements inside `tile_data`.
            let ptrs_b = unsafe { contiguous_row_ptrs8(base_b, n_cols) };
            let nodes_b: [usize; 8] =
                core::array::from_fn(|k| cont_nodes[slots_b[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< compact.len()`.
            let vals_b = unsafe { finish_compact_8_rows::<NO_NAN, true>(compact, nodes_b, ptrs_b) };
            add_f64x8_in_place(
                (&mut tile_out[lr + 8..lr + 16]).try_into().unwrap(),
                &vals_b,
            );

            lr += 16;
            row_off += 16 * n_cols;
        }
        if lr + 8 <= tile_rows {
            // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
            let base = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `base` covers `8 * n_cols <= i32::MAX` elements.
            let la = unsafe { eval_8_leaves::<6, MIXED_DEF>(arr, base, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            // SAFETY: `base` covers `8 * n_cols` live `f32` elements inside `tile_data`.
            let ptrs = unsafe { contiguous_row_ptrs8(base, n_cols) };
            let node_ids: [usize; 8] =
                core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< compact.len()`.
            let vals = unsafe { finish_compact_8_rows::<NO_NAN, true>(compact, node_ids, ptrs) };
            add_f64x8_in_place((&mut tile_out[lr..lr + 8]).try_into().unwrap(), &vals);
            lr += 8;
            row_off += stride8;
        }
        while lr < tile_rows {
            let row = &tile_data[row_off..row_off + n_cols];
            // SAFETY: Caller guarantees every materialized `arr.features[1..64] < n_cols`.
            let slot = unsafe { eval_1_slot::<MIXED_DEF>(arr, row) };
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< compact.len()`.
            let val = unsafe {
                finish_compact_1_row::<NO_NAN>(compact, cont_nodes[slot] as usize, row.as_ptr())
            };
            tile_out[lr] += val;
            lr += 1;
            row_off += n_cols;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_hybrid_mostly_dense_compact_scalar<const MIXED_DEF: bool, const NO_NAN: bool>(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        compact: &[CompactNodeF32],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
    ) {
        let tile_rows = tile_out.len();
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let tile_ptr = tile_data.as_ptr();
        let leaves_ptr = arr.leaves.as_ptr();
        let stride8 = 8 * n_cols;
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));
        let mut slots_a = [0u32; 8];
        let mut slots_b = [0u32; 8];

        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr + 16 <= tile_rows {
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_a = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_b = unsafe { tile_ptr.add(row_off + stride8) };
            // SAFETY: `base_a` and `base_b` each cover `8 * n_cols <= i32::MAX` elements.
            let (la, lb) =
                unsafe { eval_16_leaves::<6, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            store_u32x8(&mut slots_b, lb);

            if !any_cont_u32x8(cont_mask, &slots_a) {
                let la_lo = _mm256_castsi256_si128(la);
                let la_hi = _mm256_extracti128_si256::<1>(la);
                // SAFETY: Every lane in `la_lo` is masked to `0..64`.
                let va_lo = unsafe { gather_f64x4(leaves_ptr, la_lo) };
                // SAFETY: Every lane in `la_hi` is masked to `0..64`.
                let va_hi = unsafe { gather_f64x4(leaves_ptr, la_hi) };
                add_store_f64x4((&mut tile_out[lr..lr + 4]).try_into().unwrap(), va_lo);
                add_store_f64x4((&mut tile_out[lr + 4..lr + 8]).try_into().unwrap(), va_hi);
            } else {
                // SAFETY: `base_a` covers `8 * n_cols` live `f32` elements inside `tile_data`.
                let ptrs_a = unsafe { contiguous_row_ptrs8(base_a, n_cols) };
                let nodes_a: [usize; 8] =
                    core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
                // SAFETY: Every `cont_nodes[0..64]` is a validated node `< compact.len()`.
                let vals_a =
                    unsafe { finish_compact_8_rows::<NO_NAN, false>(compact, nodes_a, ptrs_a) };
                add_f64x8_in_place((&mut tile_out[lr..lr + 8]).try_into().unwrap(), &vals_a);
            }

            if !any_cont_u32x8(cont_mask, &slots_b) {
                let lb_lo = _mm256_castsi256_si128(lb);
                let lb_hi = _mm256_extracti128_si256::<1>(lb);
                // SAFETY: Every lane in `lb_lo` is masked to `0..64`.
                let vb_lo = unsafe { gather_f64x4(leaves_ptr, lb_lo) };
                // SAFETY: Every lane in `lb_hi` is masked to `0..64`.
                let vb_hi = unsafe { gather_f64x4(leaves_ptr, lb_hi) };
                add_store_f64x4((&mut tile_out[lr + 8..lr + 12]).try_into().unwrap(), vb_lo);
                add_store_f64x4((&mut tile_out[lr + 12..lr + 16]).try_into().unwrap(), vb_hi);
            } else {
                // SAFETY: `base_b` covers `8 * n_cols` live `f32` elements inside `tile_data`.
                let ptrs_b = unsafe { contiguous_row_ptrs8(base_b, n_cols) };
                let nodes_b: [usize; 8] =
                    core::array::from_fn(|k| cont_nodes[slots_b[k] as usize] as usize);
                // SAFETY: Every `cont_nodes[0..64]` is a validated node `< compact.len()`.
                let vals_b =
                    unsafe { finish_compact_8_rows::<NO_NAN, false>(compact, nodes_b, ptrs_b) };
                add_f64x8_in_place(
                    (&mut tile_out[lr + 8..lr + 16]).try_into().unwrap(),
                    &vals_b,
                );
            }

            lr += 16;
            row_off += 16 * n_cols;
        }
        if lr + 8 <= tile_rows {
            // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
            let base = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `base` covers `8 * n_cols <= i32::MAX` elements.
            let la = unsafe { eval_8_leaves::<6, MIXED_DEF>(arr, base, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            if !any_cont_u32x8(cont_mask, &slots_a) {
                let la_lo = _mm256_castsi256_si128(la);
                let la_hi = _mm256_extracti128_si256::<1>(la);
                // SAFETY: Every lane in `la_lo` is masked to `0..64`.
                let va_lo = unsafe { gather_f64x4(leaves_ptr, la_lo) };
                // SAFETY: Every lane in `la_hi` is masked to `0..64`.
                let va_hi = unsafe { gather_f64x4(leaves_ptr, la_hi) };
                add_store_f64x4((&mut tile_out[lr..lr + 4]).try_into().unwrap(), va_lo);
                add_store_f64x4((&mut tile_out[lr + 4..lr + 8]).try_into().unwrap(), va_hi);
            } else {
                // SAFETY: `base` covers `8 * n_cols` live `f32` elements inside `tile_data`.
                let ptrs = unsafe { contiguous_row_ptrs8(base, n_cols) };
                let node_ids: [usize; 8] =
                    core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
                // SAFETY: Every `cont_nodes[0..64]` is a validated node `< compact.len()`.
                let vals =
                    unsafe { finish_compact_8_rows::<NO_NAN, false>(compact, node_ids, ptrs) };
                add_f64x8_in_place((&mut tile_out[lr..lr + 8]).try_into().unwrap(), &vals);
            }
            lr += 8;
            row_off += stride8;
        }
        while lr < tile_rows {
            let row = &tile_data[row_off..row_off + n_cols];
            // SAFETY: Caller guarantees every materialized `arr.features[1..64] < n_cols`.
            let slot = unsafe { eval_1_slot::<MIXED_DEF>(arr, row) };
            let val = if ((cont_mask >> slot) & 1) == 0 {
                arr.leaves[slot]
            } else {
                // SAFETY: Set bit of `cont_mask` guarantees `cont_nodes[slot]` is internal `< compact.len()`.
                unsafe {
                    finish_compact_1_row::<NO_NAN>(compact, cont_nodes[slot] as usize, row.as_ptr())
                }
            };
            tile_out[lr] += val;
            lr += 1;
            row_off += n_cols;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_hybrid_sparse_compact_scalar<const MIXED_DEF: bool, const NO_NAN: bool>(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        compact: &[CompactNodeF32],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        tile_vals: &mut [f64; HYBRID_SUB_TILE],
        tail_rows: &mut [u16; HYBRID_SUB_TILE],
        tail_nodes: &mut [u32; HYBRID_SUB_TILE],
    ) {
        const MASK: usize = HYBRID_SUB_TILE - 1;
        let tile_rows = tile_out.len();
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));
        let leaves_ptr = arr.leaves.as_ptr();
        let stride8 = 8 * n_cols;
        let mut slots_a = [0u32; 8];
        let mut slots_b = [0u32; 8];

        let mut sub_off = 0usize;
        while sub_off < tile_rows {
            let sub_len = (tile_rows - sub_off).min(HYBRID_SUB_TILE);
            let sub_data = &tile_data[sub_off * n_cols..(sub_off + sub_len) * n_cols];
            let sub_ptr = sub_data.as_ptr();
            let mut tail_count = 0usize;
            let mut lr = 0usize;
            let mut row_off = 0usize;
            while lr + 16 <= sub_len {
                // SAFETY: `row_off + 16 * n_cols <= sub_data.len()`.
                let base_a = unsafe { sub_ptr.add(row_off) };
                // SAFETY: `row_off + 16 * n_cols <= sub_data.len()`.
                let base_b = unsafe { sub_ptr.add(row_off + stride8) };
                // SAFETY: `base_a` and `base_b` each cover `8 * n_cols <= i32::MAX` elements.
                let (la, lb) = unsafe {
                    eval_16_leaves::<6, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0)
                };
                store_u32x8(&mut slots_a, la);
                store_u32x8(&mut slots_b, lb);

                if !any_cont_u32x8(cont_mask, &slots_a) {
                    let la_lo = _mm256_castsi256_si128(la);
                    let la_hi = _mm256_extracti128_si256::<1>(la);
                    // SAFETY: Every lane in `la_lo` is masked to `0..64`.
                    let va_lo = unsafe { gather_f64x4(leaves_ptr, la_lo) };
                    // SAFETY: Every lane in `la_hi` is masked to `0..64`.
                    let va_hi = unsafe { gather_f64x4(leaves_ptr, la_hi) };
                    store_f64x4((&mut tile_vals[lr..lr + 4]).try_into().unwrap(), va_lo);
                    store_f64x4((&mut tile_vals[lr + 4..lr + 8]).try_into().unwrap(), va_hi);
                } else {
                    for lane in 0..8 {
                        let slot = slots_a[lane] as usize;
                        tile_vals[lr + lane] = arr.leaves[slot];
                        let is_cont = ((cont_mask >> slot) & 1) as usize;
                        tail_rows[tail_count & MASK] = (lr + lane) as u16;
                        tail_nodes[tail_count & MASK] = cont_nodes[slot];
                        tail_count += is_cont;
                    }
                }
                if !any_cont_u32x8(cont_mask, &slots_b) {
                    let lb_lo = _mm256_castsi256_si128(lb);
                    let lb_hi = _mm256_extracti128_si256::<1>(lb);
                    // SAFETY: Every lane in `lb_lo` is masked to `0..64`.
                    let vb_lo = unsafe { gather_f64x4(leaves_ptr, lb_lo) };
                    // SAFETY: Every lane in `lb_hi` is masked to `0..64`.
                    let vb_hi = unsafe { gather_f64x4(leaves_ptr, lb_hi) };
                    store_f64x4((&mut tile_vals[lr + 8..lr + 12]).try_into().unwrap(), vb_lo);
                    store_f64x4(
                        (&mut tile_vals[lr + 12..lr + 16]).try_into().unwrap(),
                        vb_hi,
                    );
                } else {
                    for lane in 0..8 {
                        let slot = slots_b[lane] as usize;
                        tile_vals[lr + 8 + lane] = arr.leaves[slot];
                        let is_cont = ((cont_mask >> slot) & 1) as usize;
                        tail_rows[tail_count & MASK] = (lr + 8 + lane) as u16;
                        tail_nodes[tail_count & MASK] = cont_nodes[slot];
                        tail_count += is_cont;
                    }
                }
                lr += 16;
                row_off += 16 * n_cols;
            }
            if lr + 8 <= sub_len {
                // SAFETY: `row_off + 8 * n_cols <= sub_data.len()`.
                let base = unsafe { sub_ptr.add(row_off) };
                // SAFETY: `base` covers `8 * n_cols <= i32::MAX` elements.
                let la = unsafe { eval_8_leaves::<6, MIXED_DEF>(arr, base, row_offsets, elem0) };
                store_u32x8(&mut slots_a, la);
                if !any_cont_u32x8(cont_mask, &slots_a) {
                    let la_lo = _mm256_castsi256_si128(la);
                    let la_hi = _mm256_extracti128_si256::<1>(la);
                    // SAFETY: Every lane in `la_lo` is masked to `0..64`.
                    let va_lo = unsafe { gather_f64x4(leaves_ptr, la_lo) };
                    // SAFETY: Every lane in `la_hi` is masked to `0..64`.
                    let va_hi = unsafe { gather_f64x4(leaves_ptr, la_hi) };
                    store_f64x4((&mut tile_vals[lr..lr + 4]).try_into().unwrap(), va_lo);
                    store_f64x4((&mut tile_vals[lr + 4..lr + 8]).try_into().unwrap(), va_hi);
                } else {
                    for lane in 0..8 {
                        let slot = slots_a[lane] as usize;
                        tile_vals[lr + lane] = arr.leaves[slot];
                        let is_cont = ((cont_mask >> slot) & 1) as usize;
                        tail_rows[tail_count & MASK] = (lr + lane) as u16;
                        tail_nodes[tail_count & MASK] = cont_nodes[slot];
                        tail_count += is_cont;
                    }
                }
                lr += 8;
                row_off += stride8;
            }
            while lr < sub_len {
                let row = &sub_data[row_off..row_off + n_cols];
                // SAFETY: Caller guarantees every materialized `arr.features[1..64] < n_cols`.
                let slot = unsafe { eval_1_slot::<MIXED_DEF>(arr, row) };
                tile_vals[lr] = arr.leaves[slot];
                let is_cont = ((cont_mask >> slot) & 1) as usize;
                tail_rows[tail_count & MASK] = lr as u16;
                tail_nodes[tail_count & MASK] = cont_nodes[slot];
                tail_count += is_cont;
                lr += 1;
                row_off += n_cols;
            }

            let mut ti = 0usize;
            while ti + 8 <= tail_count {
                let local_rows: [usize; 8] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
                let node_ids: [usize; 8] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
                let row_ptrs: [*const f32; 8] = core::array::from_fn(|k| {
                    // SAFETY: Every compacted `local_rows[k] < sub_len`.
                    unsafe { sub_ptr.add(local_rows[k] * n_cols) }
                });
                // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< compact.len()`.
                let vals =
                    unsafe { finish_compact_8_rows::<NO_NAN, true>(compact, node_ids, row_ptrs) };
                for k in 0..8 {
                    tile_vals[local_rows[k] & MASK] = vals[k];
                }
                ti += 8;
            }
            if ti + 4 <= tail_count {
                let local_rows: [usize; 4] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
                let node_ids: [usize; 4] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
                let row_ptrs: [*const f32; 4] = core::array::from_fn(|k| {
                    // SAFETY: Every compacted `local_rows[k] < sub_len`.
                    unsafe { sub_ptr.add(local_rows[k] * n_cols) }
                });
                // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< compact.len()`.
                let vals =
                    unsafe { finish_compact_4_rows::<NO_NAN, true>(compact, node_ids, row_ptrs) };
                for k in 0..4 {
                    tile_vals[local_rows[k] & MASK] = vals[k];
                }
                ti += 4;
            }
            while ti < tail_count {
                let r = tail_rows[ti] as usize;
                // SAFETY: `r < sub_len`.
                let row_ptr = unsafe { sub_ptr.add(r * n_cols) };
                // SAFETY: `tail_nodes[ti]` is a validated internal node `< compact.len()`.
                let val = unsafe {
                    finish_compact_1_row::<NO_NAN>(compact, tail_nodes[ti] as usize, row_ptr)
                };
                tile_vals[r & MASK] = val;
                ti += 1;
            }
            for (dst, &val) in tile_out[sub_off..sub_off + sub_len]
                .iter_mut()
                .zip(&tile_vals[..sub_len])
            {
                *dst += val;
            }
            sub_off += sub_len;
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn eval_loaded_hybrid_compact_scalar(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        any_default_right: bool,
        no_nan: bool,
        tail_cmp_mode: u8,
        nodes: &[TreeNode],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        tile_vals: &mut [f64; HYBRID_SUB_TILE],
        tail_rows: &mut [u16; HYBRID_SUB_TILE],
        tail_nodes: &mut [u32; HYBRID_SUB_TILE],
    ) {
        let mut buf = [MaybeUninit::<CompactNodeF32>::uninit(); COMPACT_DEEP_MAX_NODES];
        match tail_cmp_mode {
            NUM_CMP_LE => build_compact_nodes::<NUM_CMP_LE>(nodes, &mut buf),
            NUM_CMP_LT => build_compact_nodes::<NUM_CMP_LT>(nodes, &mut buf),
            _ => build_compact_nodes::<NUM_CMP_MIXED>(nodes, &mut buf),
        }
        // SAFETY: `build_compact_nodes` initialized `buf[0..nodes.len()]` completely.
        let compact = unsafe {
            core::slice::from_raw_parts(buf.as_ptr().cast::<CompactNodeF32>(), nodes.len())
        };
        let mixed_def = any_default_right && !no_nan;
        if cont_mask == u64::MAX {
            match (mixed_def, no_nan) {
                // SAFETY: Caller asserted AVX2, row/feature bounds, and `no_nan` accuracy.
                (false, true) => unsafe {
                    eval_hybrid_dense_compact_scalar::<false, true>(
                        arr, cont_nodes, compact, data, n_cols, row_start, tile_out,
                    );
                },
                // SAFETY: Same contract.
                (false, false) => unsafe {
                    eval_hybrid_dense_compact_scalar::<false, false>(
                        arr, cont_nodes, compact, data, n_cols, row_start, tile_out,
                    );
                },
                // SAFETY: Same contract.
                (true, _) => unsafe {
                    eval_hybrid_dense_compact_scalar::<true, false>(
                        arr, cont_nodes, compact, data, n_cols, row_start, tile_out,
                    );
                },
            }
        } else if cont_mask.count_ones() >= HYBRID_DENSE_FRONTIER_MIN_SLOTS {
            match (mixed_def, no_nan) {
                // SAFETY: Caller asserted AVX2, row/feature bounds, and `no_nan` accuracy.
                (false, true) => unsafe {
                    eval_hybrid_mostly_dense_compact_scalar::<false, true>(
                        arr, cont_nodes, cont_mask, compact, data, n_cols, row_start, tile_out,
                    );
                },
                // SAFETY: Same contract.
                (false, false) => unsafe {
                    eval_hybrid_mostly_dense_compact_scalar::<false, false>(
                        arr, cont_nodes, cont_mask, compact, data, n_cols, row_start, tile_out,
                    );
                },
                // SAFETY: Same contract.
                (true, _) => unsafe {
                    eval_hybrid_mostly_dense_compact_scalar::<true, false>(
                        arr, cont_nodes, cont_mask, compact, data, n_cols, row_start, tile_out,
                    );
                },
            }
        } else {
            match (mixed_def, no_nan) {
                // SAFETY: Caller asserted AVX2, row/feature bounds, and `no_nan` accuracy.
                (false, true) => unsafe {
                    eval_hybrid_sparse_compact_scalar::<false, true>(
                        arr, cont_nodes, cont_mask, compact, data, n_cols, row_start, tile_out,
                        tile_vals, tail_rows, tail_nodes,
                    );
                },
                // SAFETY: Same contract.
                (false, false) => unsafe {
                    eval_hybrid_sparse_compact_scalar::<false, false>(
                        arr, cont_nodes, cont_mask, compact, data, n_cols, row_start, tile_out,
                        tile_vals, tail_rows, tail_nodes,
                    );
                },
                // SAFETY: Same contract.
                (true, _) => unsafe {
                    eval_hybrid_sparse_compact_scalar::<true, false>(
                        arr, cont_nodes, cont_mask, compact, data, n_cols, row_start, tile_out,
                        tile_vals, tail_rows, tail_nodes,
                    );
                },
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_loaded_hybrid_scalar_mode(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        any_default_right: bool,
        no_nan: bool,
        tail_cmp_mode: u8,
        tree_n_features: usize,
        nodes: &[TreeNode],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        tile_vals: &mut [f64; HYBRID_SUB_TILE],
        tail_rows: &mut [u16; HYBRID_SUB_TILE],
        tail_nodes: &mut [u32; HYBRID_SUB_TILE],
    ) {
        assert!(
            std::arch::is_x86_feature_detected!("avx2"),
            "AVX2 dispatch invoked without CPU support"
        );
        if nodes.len() <= COMPACT_DEEP_MAX_NODES
            && tree_n_features <= (u16::MAX as usize) + 1
            && tile_out.len() >= compact_deep_min_rows(nodes.len())
        {
            eval_loaded_hybrid_compact_scalar(
                arr,
                cont_nodes,
                cont_mask,
                any_default_right,
                no_nan,
                tail_cmp_mode,
                nodes,
                data,
                n_cols,
                row_start,
                tile_out,
                tile_vals,
                tail_rows,
                tail_nodes,
            );
            return;
        }
        eval_loaded_hybrid_scalar_inner(
            arr,
            cont_nodes,
            cont_mask,
            any_default_right && !no_nan,
            no_nan,
            tail_cmp_mode,
            nodes,
            data,
            n_cols,
            row_start,
            tile_out,
            tile_vals,
            tail_rows,
            tail_nodes,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_loaded_hybrid_scalar_inner(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        any_default_right: bool,
        no_nan: bool,
        tail_cmp_mode: u8,
        nodes: &[TreeNode],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        tile_vals: &mut [f64; HYBRID_SUB_TILE],
        tail_rows: &mut [u16; HYBRID_SUB_TILE],
        tail_nodes: &mut [u32; HYBRID_SUB_TILE],
    ) {
        if cont_mask == u64::MAX {
            let eval_fn: HybridDenseScalarF32Fn = match (any_default_right, tail_cmp_mode, no_nan) {
                (false, NUM_CMP_LE, true) => eval_hybrid_dense_scalar::<false, NUM_CMP_LE, true>,
                (false, NUM_CMP_LE, false) => eval_hybrid_dense_scalar::<false, NUM_CMP_LE, false>,
                (true, NUM_CMP_LE, _) => eval_hybrid_dense_scalar::<true, NUM_CMP_LE, false>,
                (false, NUM_CMP_LT, true) => eval_hybrid_dense_scalar::<false, NUM_CMP_LT, true>,
                (false, NUM_CMP_LT, false) => eval_hybrid_dense_scalar::<false, NUM_CMP_LT, false>,
                (true, NUM_CMP_LT, _) => eval_hybrid_dense_scalar::<true, NUM_CMP_LT, false>,
                (false, _, true) => eval_hybrid_dense_scalar::<false, NUM_CMP_MIXED, true>,
                (false, _, false) => eval_hybrid_dense_scalar::<false, NUM_CMP_MIXED, false>,
                (true, _, _) => eval_hybrid_dense_scalar::<true, NUM_CMP_MIXED, false>,
            };
            // SAFETY: Caller asserted AVX2 support, verified row/feature bounds, `no_nan`
            // accuracy, and `cont_mask == u64::MAX` guarantees all 64 `cont_nodes` are internal.
            unsafe { eval_fn(arr, cont_nodes, nodes, data, n_cols, row_start, tile_out) };
        } else if cont_mask.count_ones() >= HYBRID_DENSE_FRONTIER_MIN_SLOTS {
            let eval_fn: HybridMostlyDenseScalarF32Fn =
                match (any_default_right, tail_cmp_mode, no_nan) {
                    (false, NUM_CMP_LE, true) => {
                        eval_hybrid_mostly_dense_scalar::<false, NUM_CMP_LE, true>
                    }
                    (false, NUM_CMP_LE, false) => {
                        eval_hybrid_mostly_dense_scalar::<false, NUM_CMP_LE, false>
                    }
                    (true, NUM_CMP_LE, _) => {
                        eval_hybrid_mostly_dense_scalar::<true, NUM_CMP_LE, false>
                    }
                    (false, NUM_CMP_LT, true) => {
                        eval_hybrid_mostly_dense_scalar::<false, NUM_CMP_LT, true>
                    }
                    (false, NUM_CMP_LT, false) => {
                        eval_hybrid_mostly_dense_scalar::<false, NUM_CMP_LT, false>
                    }
                    (true, NUM_CMP_LT, _) => {
                        eval_hybrid_mostly_dense_scalar::<true, NUM_CMP_LT, false>
                    }
                    (false, _, true) => {
                        eval_hybrid_mostly_dense_scalar::<false, NUM_CMP_MIXED, true>
                    }
                    (false, _, false) => {
                        eval_hybrid_mostly_dense_scalar::<false, NUM_CMP_MIXED, false>
                    }
                    (true, _, _) => eval_hybrid_mostly_dense_scalar::<true, NUM_CMP_MIXED, false>,
                };
            // SAFETY: Caller asserted AVX2 support, verified bounds, and `no_nan` accuracy.
            unsafe {
                eval_fn(
                    arr, cont_nodes, cont_mask, nodes, data, n_cols, row_start, tile_out,
                );
            }
        } else {
            let eval_fn: HybridSparseScalarF32Fn = match (any_default_right, tail_cmp_mode, no_nan)
            {
                (false, NUM_CMP_LE, true) => eval_hybrid_sparse_scalar::<false, NUM_CMP_LE, true>,
                (false, NUM_CMP_LE, false) => eval_hybrid_sparse_scalar::<false, NUM_CMP_LE, false>,
                (true, NUM_CMP_LE, _) => eval_hybrid_sparse_scalar::<true, NUM_CMP_LE, false>,
                (false, NUM_CMP_LT, true) => eval_hybrid_sparse_scalar::<false, NUM_CMP_LT, true>,
                (false, NUM_CMP_LT, false) => eval_hybrid_sparse_scalar::<false, NUM_CMP_LT, false>,
                (true, NUM_CMP_LT, _) => eval_hybrid_sparse_scalar::<true, NUM_CMP_LT, false>,
                (false, _, true) => eval_hybrid_sparse_scalar::<false, NUM_CMP_MIXED, true>,
                (false, _, false) => eval_hybrid_sparse_scalar::<false, NUM_CMP_MIXED, false>,
                (true, _, _) => eval_hybrid_sparse_scalar::<true, NUM_CMP_MIXED, false>,
            };
            // SAFETY: Caller asserted AVX2 support, verified bounds, and `no_nan` accuracy.
            unsafe {
                eval_fn(
                    arr, cont_nodes, cont_mask, nodes, data, n_cols, row_start, tile_out,
                    tile_vals, tail_rows, tail_nodes,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_loaded_hybrid_scalar(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        any_default_right: bool,
        tail_cmp_mode: u8,
        nodes: &[TreeNode],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        tile_vals: &mut [f64; HYBRID_SUB_TILE],
        tail_rows: &mut [u16; HYBRID_SUB_TILE],
        tail_nodes: &mut [u32; HYBRID_SUB_TILE],
    ) {
        assert!(
            std::arch::is_x86_feature_detected!("avx2"),
            "AVX2 dispatch invoked without CPU support"
        );
        eval_loaded_hybrid_scalar_inner(
            arr,
            cont_nodes,
            cont_mask,
            any_default_right,
            false,
            tail_cmp_mode,
            nodes,
            data,
            n_cols,
            row_start,
            tile_out,
            tile_vals,
            tail_rows,
            tail_nodes,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_hybrid_scalar(
        scratch: &mut ArrayTreeScratch,
        nodes: &[TreeNode],
        tail_cmp_mode: u8,
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
    ) {
        let (cont_mask, any_default_right) = scratch.load_from_flat_tree_hybrid_f32(nodes);
        let cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES] = scratch.src_nodes
            [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES]
            .try_into()
            .expect("depth-6 continuation slice has exact length ARRAY_TREE_MAX_LEAVES");
        eval_loaded_hybrid_scalar(
            &scratch.tree_f32,
            cont_nodes,
            cont_mask,
            any_default_right,
            tail_cmp_mode,
            nodes,
            data,
            n_cols,
            row_start,
            tile_out,
            &mut scratch.tile_vals,
            &mut scratch.tail_rows,
            &mut scratch.tail_nodes,
        );
    }

    type HybridDenseMultiF32Fn = unsafe fn(
        &FlatArrayTreeF32,
        &[u32; ARRAY_TREE_MAX_LEAVES],
        &[TreeNode],
        &[f32],
        usize,
        usize,
        &mut [f64],
        usize,
        usize,
    );
    type HybridMostlyDenseMultiF32Fn = unsafe fn(
        &FlatArrayTreeF32,
        &[u32; ARRAY_TREE_MAX_LEAVES],
        u64,
        &[TreeNode],
        &[f32],
        usize,
        usize,
        &mut [f64],
        usize,
        usize,
    );
    type HybridSparseMultiF32Fn = unsafe fn(
        &FlatArrayTreeF32,
        &[u32; ARRAY_TREE_MAX_LEAVES],
        u64,
        &[TreeNode],
        &[f32],
        usize,
        usize,
        &mut [f64],
        usize,
        usize,
        &mut [f64; HYBRID_SUB_TILE],
        &mut [u16; HYBRID_SUB_TILE],
        &mut [u32; HYBRID_SUB_TILE],
    );

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_loaded_hybrid_multi(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        any_default_right: bool,
        tail_cmp_mode: u8,
        nodes: &[TreeNode],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
        out_idx: usize,
        tile_vals: &mut [f64; HYBRID_SUB_TILE],
        tail_rows: &mut [u16; HYBRID_SUB_TILE],
        tail_nodes: &mut [u32; HYBRID_SUB_TILE],
    ) {
        assert!(
            std::arch::is_x86_feature_detected!("avx2"),
            "AVX2 dispatch invoked without CPU support"
        );
        if cont_mask == u64::MAX {
            let eval_fn: HybridDenseMultiF32Fn = match (any_default_right, tail_cmp_mode) {
                (false, NUM_CMP_LE) => eval_hybrid_dense_multi::<false, NUM_CMP_LE>,
                (true, NUM_CMP_LE) => eval_hybrid_dense_multi::<true, NUM_CMP_LE>,
                (false, NUM_CMP_LT) => eval_hybrid_dense_multi::<false, NUM_CMP_LT>,
                (true, NUM_CMP_LT) => eval_hybrid_dense_multi::<true, NUM_CMP_LT>,
                (false, _) => eval_hybrid_dense_multi::<false, NUM_CMP_MIXED>,
                (true, _) => eval_hybrid_dense_multi::<true, NUM_CMP_MIXED>,
            };
            // SAFETY: Preceding `assert!` verified AVX2 support, caller verified row/feature/channel
            // bounds and `8 * n_cols <= i32::MAX`, and `cont_mask == u64::MAX` guarantees all 64
            // `cont_nodes` entries are valid internal node indices.
            unsafe {
                eval_fn(
                    arr,
                    cont_nodes,
                    nodes,
                    data,
                    n_cols,
                    row_start,
                    tile_out,
                    num_outputs,
                    out_idx,
                );
            }
        } else if cont_mask.count_ones() >= HYBRID_DENSE_FRONTIER_MIN_SLOTS {
            let eval_fn: HybridMostlyDenseMultiF32Fn = match (any_default_right, tail_cmp_mode) {
                (false, NUM_CMP_LE) => eval_hybrid_mostly_dense_multi::<false, NUM_CMP_LE>,
                (true, NUM_CMP_LE) => eval_hybrid_mostly_dense_multi::<true, NUM_CMP_LE>,
                (false, NUM_CMP_LT) => eval_hybrid_mostly_dense_multi::<false, NUM_CMP_LT>,
                (true, NUM_CMP_LT) => eval_hybrid_mostly_dense_multi::<true, NUM_CMP_LT>,
                (false, _) => eval_hybrid_mostly_dense_multi::<false, NUM_CMP_MIXED>,
                (true, _) => eval_hybrid_mostly_dense_multi::<true, NUM_CMP_MIXED>,
            };
            // SAFETY: Preceding `assert!` verified AVX2 support, caller verified row/feature/channel
            // bounds and `8 * n_cols <= i32::MAX`, and `(arr, cont_nodes, cont_mask)` were
            // populated from validated `nodes`.
            unsafe {
                eval_fn(
                    arr,
                    cont_nodes,
                    cont_mask,
                    nodes,
                    data,
                    n_cols,
                    row_start,
                    tile_out,
                    num_outputs,
                    out_idx,
                );
            }
        } else {
            let eval_fn: HybridSparseMultiF32Fn = match (any_default_right, tail_cmp_mode) {
                (false, NUM_CMP_LE) => eval_hybrid_sparse_multi::<false, NUM_CMP_LE>,
                (true, NUM_CMP_LE) => eval_hybrid_sparse_multi::<true, NUM_CMP_LE>,
                (false, NUM_CMP_LT) => eval_hybrid_sparse_multi::<false, NUM_CMP_LT>,
                (true, NUM_CMP_LT) => eval_hybrid_sparse_multi::<true, NUM_CMP_LT>,
                (false, _) => eval_hybrid_sparse_multi::<false, NUM_CMP_MIXED>,
                (true, _) => eval_hybrid_sparse_multi::<true, NUM_CMP_MIXED>,
            };
            // SAFETY: Preceding `assert!` verified AVX2 support, caller verified row/feature/channel
            // bounds and `8 * n_cols <= i32::MAX`, and `(arr, cont_nodes, cont_mask)` were
            // populated from validated `nodes`.
            unsafe {
                eval_fn(
                    arr,
                    cont_nodes,
                    cont_mask,
                    nodes,
                    data,
                    n_cols,
                    row_start,
                    tile_out,
                    num_outputs,
                    out_idx,
                    tile_vals,
                    tail_rows,
                    tail_nodes,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_hybrid_multi(
        scratch: &mut ArrayTreeScratch,
        nodes: &[TreeNode],
        tail_cmp_mode: u8,
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
        out_idx: usize,
    ) {
        let (cont_mask, any_default_right) = scratch.load_from_flat_tree_hybrid_f32(nodes);
        let cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES] = scratch.src_nodes
            [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES]
            .try_into()
            .expect("depth-6 continuation slice has exact length ARRAY_TREE_MAX_LEAVES");
        eval_loaded_hybrid_multi(
            &scratch.tree_f32,
            cont_nodes,
            cont_mask,
            any_default_right,
            tail_cmp_mode,
            nodes,
            data,
            n_cols,
            row_start,
            tile_out,
            num_outputs,
            out_idx,
            &mut scratch.tile_vals,
            &mut scratch.tail_rows,
            &mut scratch.tail_nodes,
        );
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_tile_shared<const D: usize, const MIXED_DEF: bool>(
        arr: &FlatArrayTreeF32,
        slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
        tree_probs: &[f64],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
    ) {
        let tile_rows = tile_out.len() / num_outputs;
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let tile_ptr = tile_data.as_ptr();
        let stride8 = 8 * n_cols;
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));
        let mut slots_a = [0u32; 8];
        let mut slots_b = [0u32; 8];

        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr + 16 <= tile_rows {
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_a = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_b = unsafe { tile_ptr.add(row_off + stride8) };
            // SAFETY: `base_a` and `base_b` each cover `8 * n_cols <= i32::MAX` elements.
            let (la, lb) =
                unsafe { eval_16_leaves::<D, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            store_u32x8(&mut slots_b, lb);
            let lids_a = slots_a.map(|slot| slot_lids[slot as usize]);
            let lids_b = slots_b.map(|slot| slot_lids[slot as usize]);
            acc_shared_probs_8(
                &mut tile_out[lr * num_outputs..(lr + 8) * num_outputs],
                &lids_a,
                tree_probs,
                num_outputs,
            );
            acc_shared_probs_8(
                &mut tile_out[(lr + 8) * num_outputs..(lr + 16) * num_outputs],
                &lids_b,
                tree_probs,
                num_outputs,
            );
            lr += 16;
            row_off += 16 * n_cols;
        }
        if lr + 8 <= tile_rows {
            // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
            let base = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `base` covers `8 * n_cols <= i32::MAX` elements.
            let la = unsafe { eval_8_leaves::<D, MIXED_DEF>(arr, base, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            let lids_a = slots_a.map(|slot| slot_lids[slot as usize]);
            acc_shared_probs_8(
                &mut tile_out[lr * num_outputs..(lr + 8) * num_outputs],
                &lids_a,
                tree_probs,
                num_outputs,
            );
            lr += 8;
            row_off += stride8;
        }
        while lr < tile_rows {
            let row = &tile_data[row_off..row_off + n_cols];
            // SAFETY: Caller guarantees every materialized `arr.features[1..(1 << D)] < n_cols`.
            let slot = unsafe { eval_1_slot_const::<D, MIXED_DEF>(arr, row) };
            acc_shared_probs_1(
                &mut tile_out[lr * num_outputs..(lr + 1) * num_outputs],
                slot_lids[slot],
                tree_probs,
                num_outputs,
            );
            lr += 1;
            row_off += n_cols;
        }
    }

    type EvalSharedF32Fn = unsafe fn(
        &FlatArrayTreeF32,
        &[u32; ARRAY_TREE_MAX_LEAVES],
        &[f64],
        &[f32],
        usize,
        usize,
        &mut [f64],
        usize,
    );

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_loaded_shared(
        arr: &FlatArrayTreeF32,
        slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
        depth: usize,
        any_default_right: bool,
        tree_probs: &[f64],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
    ) {
        assert!(
            std::arch::is_x86_feature_detected!("avx2"),
            "AVX2 dispatch invoked without CPU support"
        );
        let eval_fn: EvalSharedF32Fn = match (depth, any_default_right) {
            (1, false) => eval_tile_shared::<1, false>,
            (1, true) => eval_tile_shared::<1, true>,
            (2, false) => eval_tile_shared::<2, false>,
            (2, true) => eval_tile_shared::<2, true>,
            (3, false) => eval_tile_shared::<3, false>,
            (3, true) => eval_tile_shared::<3, true>,
            (4, false) => eval_tile_shared::<4, false>,
            (4, true) => eval_tile_shared::<4, true>,
            (5, false) => eval_tile_shared::<5, false>,
            (5, true) => eval_tile_shared::<5, true>,
            (_, false) => eval_tile_shared::<6, false>,
            (_, true) => eval_tile_shared::<6, true>,
        };
        // SAFETY: Preceding `assert!` verified AVX2 support, caller verified row/feature/table
        // bounds and `8 * n_cols <= i32::MAX`, and `(arr, slot_lids)` were populated from `nodes`.
        unsafe {
            eval_fn(
                arr,
                slot_lids,
                tree_probs,
                data,
                n_cols,
                row_start,
                tile_out,
                num_outputs,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_shared(
        scratch: &mut ArrayTreeScratch,
        nodes: &[TreeNode],
        depth: usize,
        tree_probs: &[f64],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
    ) {
        let any_default_right = scratch.load_from_flat_tree_f32(nodes, depth);
        populate_slot_leaf_ids_complete(nodes, depth, &scratch.src_nodes, &mut scratch.slot_lids);
        eval_loaded_shared(
            &scratch.tree_f32,
            &scratch.slot_lids,
            depth,
            any_default_right,
            tree_probs,
            data,
            n_cols,
            row_start,
            tile_out,
            num_outputs,
        );
    }

    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_hybrid_subtile_lids<const MIXED_DEF: bool, const TAIL_CMP: u8>(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        nodes: &[TreeNode],
        sub_data: &[f32],
        n_cols: usize,
        sub_len: usize,
        row_offsets: __m256i,
        elem0: __m256i,
        tile_lids: &mut [u32; HYBRID_SUB_TILE],
        tail_rows: &mut [u16; HYBRID_SUB_TILE],
        tail_nodes: &mut [u32; HYBRID_SUB_TILE],
    ) {
        debug_assert!(sub_len <= HYBRID_SUB_TILE);
        const MASK: usize = HYBRID_SUB_TILE - 1;
        let sub_ptr = sub_data.as_ptr();
        let stride8 = 8 * n_cols;
        let mut tail_count = 0usize;
        let mut slots_a = [0u32; 8];
        let mut slots_b = [0u32; 8];

        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr + 16 <= sub_len {
            // SAFETY: `row_off + 16 * n_cols <= sub_data.len()`.
            let base_a = unsafe { sub_ptr.add(row_off) };
            // SAFETY: `row_off + 16 * n_cols <= sub_data.len()`.
            let base_b = unsafe { sub_ptr.add(row_off + stride8) };
            // SAFETY: `base_a` and `base_b` each cover `8 * n_cols <= i32::MAX` elements.
            let (la, lb) =
                unsafe { eval_16_leaves::<6, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            store_u32x8(&mut slots_b, lb);

            if !any_cont_u32x8(cont_mask, &slots_a) {
                for lane in 0..8 {
                    tile_lids[lr + lane] = slot_lids[slots_a[lane] as usize];
                }
            } else {
                for lane in 0..8 {
                    let slot = slots_a[lane] as usize;
                    tile_lids[lr + lane] = slot_lids[slot];
                    let is_cont = ((cont_mask >> slot) & 1) as usize;
                    tail_rows[tail_count & MASK] = (lr + lane) as u16;
                    tail_nodes[tail_count & MASK] = cont_nodes[slot];
                    tail_count += is_cont;
                }
            }

            if !any_cont_u32x8(cont_mask, &slots_b) {
                for lane in 0..8 {
                    tile_lids[lr + 8 + lane] = slot_lids[slots_b[lane] as usize];
                }
            } else {
                for lane in 0..8 {
                    let slot = slots_b[lane] as usize;
                    tile_lids[lr + 8 + lane] = slot_lids[slot];
                    let is_cont = ((cont_mask >> slot) & 1) as usize;
                    tail_rows[tail_count & MASK] = (lr + 8 + lane) as u16;
                    tail_nodes[tail_count & MASK] = cont_nodes[slot];
                    tail_count += is_cont;
                }
            }

            lr += 16;
            row_off += 16 * n_cols;
        }
        if lr + 8 <= sub_len {
            // SAFETY: `row_off + 8 * n_cols <= sub_data.len()`.
            let base = unsafe { sub_ptr.add(row_off) };
            // SAFETY: `base` covers `8 * n_cols <= i32::MAX` elements.
            let la = unsafe { eval_8_leaves::<6, MIXED_DEF>(arr, base, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            if !any_cont_u32x8(cont_mask, &slots_a) {
                for lane in 0..8 {
                    tile_lids[lr + lane] = slot_lids[slots_a[lane] as usize];
                }
            } else {
                for lane in 0..8 {
                    let slot = slots_a[lane] as usize;
                    tile_lids[lr + lane] = slot_lids[slot];
                    let is_cont = ((cont_mask >> slot) & 1) as usize;
                    tail_rows[tail_count & MASK] = (lr + lane) as u16;
                    tail_nodes[tail_count & MASK] = cont_nodes[slot];
                    tail_count += is_cont;
                }
            }
            lr += 8;
            row_off += stride8;
        }
        while lr < sub_len {
            let row = &sub_data[row_off..row_off + n_cols];
            // SAFETY: Caller guarantees every materialized `arr.features[1..64] < n_cols`.
            let slot = unsafe { eval_1_slot::<MIXED_DEF>(arr, row) };
            tile_lids[lr] = slot_lids[slot];
            let is_cont = ((cont_mask >> slot) & 1) as usize;
            tail_rows[tail_count & MASK] = lr as u16;
            tail_nodes[tail_count & MASK] = cont_nodes[slot];
            tail_count += is_cont;
            lr += 1;
            row_off += n_cols;
        }

        let mut ti = 0usize;
        while ti + 8 <= tail_count {
            let local_rows: [usize; 8] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 8] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 8] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < sub_len`.
                unsafe { sub_ptr.add(local_rows[k] * n_cols) }
            });
            // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< nodes.len()`.
            let leaves = unsafe {
                finish_f32_8_leaf_nodes_rows::<TAIL_CMP, true>(nodes, node_ids, row_ptrs)
            };
            for k in 0..8 {
                tile_lids[local_rows[k] & MASK] = leaves[k].right_child_or_leaf_id;
            }
            ti += 8;
        }
        if ti + 4 <= tail_count {
            let local_rows: [usize; 4] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
            let node_ids: [usize; 4] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
            let row_ptrs: [*const f32; 4] = core::array::from_fn(|k| {
                // SAFETY: Every compacted `local_rows[k] < sub_len`.
                unsafe { sub_ptr.add(local_rows[k] * n_cols) }
            });
            // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< nodes.len()`.
            let leaves = unsafe {
                finish_f32_4_leaf_nodes_rows::<TAIL_CMP, true>(nodes, node_ids, row_ptrs)
            };
            for k in 0..4 {
                tile_lids[local_rows[k] & MASK] = leaves[k].right_child_or_leaf_id;
            }
            ti += 4;
        }
        while ti < tail_count {
            let r = tail_rows[ti] as usize;
            // SAFETY: `r < sub_len`, so `r * n_cols` is in bounds of `sub_data`.
            let row_ptr = unsafe { sub_ptr.add(r * n_cols) };
            // SAFETY: `tail_nodes[ti]` is a validated internal node `< nodes.len()`.
            let leaf = unsafe {
                finish_f32_1_leaf_node_from_internal::<TAIL_CMP>(
                    nodes,
                    tail_nodes[ti] as usize,
                    row_ptr,
                )
            };
            tile_lids[r & MASK] = leaf.right_child_or_leaf_id;
            ti += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_hybrid_dense_shared<const MIXED_DEF: bool, const TAIL_CMP: u8>(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        nodes: &[TreeNode],
        tree_probs: &[f64],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
    ) {
        let tile_rows = tile_out.len() / num_outputs;
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let tile_ptr = tile_data.as_ptr();
        let stride8 = 8 * n_cols;
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));
        let mut slots_a = [0u32; 8];
        let mut slots_b = [0u32; 8];

        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr + 16 <= tile_rows {
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_a = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_b = unsafe { tile_ptr.add(row_off + stride8) };
            // SAFETY: `base_a` and `base_b` each cover `8 * n_cols <= i32::MAX` elements.
            let (la, lb) =
                unsafe { eval_16_leaves::<6, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            store_u32x8(&mut slots_b, lb);

            // SAFETY: `base_a` covers `8 * n_cols` live `f32` elements inside `tile_data`.
            let ptrs_a = unsafe { contiguous_row_ptrs8(base_a, n_cols) };
            let nodes_a: [usize; 8] =
                core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< nodes.len()`.
            let leaves_a =
                unsafe { finish_f32_8_leaf_nodes_rows::<TAIL_CMP, true>(nodes, nodes_a, ptrs_a) };
            let lids_a = leaves_a.map(|n| n.right_child_or_leaf_id);
            acc_shared_probs_8(
                &mut tile_out[lr * num_outputs..(lr + 8) * num_outputs],
                &lids_a,
                tree_probs,
                num_outputs,
            );

            // SAFETY: `base_b` covers `8 * n_cols` live `f32` elements inside `tile_data`.
            let ptrs_b = unsafe { contiguous_row_ptrs8(base_b, n_cols) };
            let nodes_b: [usize; 8] =
                core::array::from_fn(|k| cont_nodes[slots_b[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< nodes.len()`.
            let leaves_b =
                unsafe { finish_f32_8_leaf_nodes_rows::<TAIL_CMP, true>(nodes, nodes_b, ptrs_b) };
            let lids_b = leaves_b.map(|n| n.right_child_or_leaf_id);
            acc_shared_probs_8(
                &mut tile_out[(lr + 8) * num_outputs..(lr + 16) * num_outputs],
                &lids_b,
                tree_probs,
                num_outputs,
            );

            lr += 16;
            row_off += 16 * n_cols;
        }
        if lr + 8 <= tile_rows {
            // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
            let base = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `base` covers `8 * n_cols <= i32::MAX` elements.
            let la = unsafe { eval_8_leaves::<6, MIXED_DEF>(arr, base, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            // SAFETY: `base` covers `8 * n_cols` live `f32` elements inside `tile_data`.
            let ptrs = unsafe { contiguous_row_ptrs8(base, n_cols) };
            let node_ids: [usize; 8] =
                core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< nodes.len()`.
            let leaves =
                unsafe { finish_f32_8_leaf_nodes_rows::<TAIL_CMP, true>(nodes, node_ids, ptrs) };
            let lids = leaves.map(|n| n.right_child_or_leaf_id);
            acc_shared_probs_8(
                &mut tile_out[lr * num_outputs..(lr + 8) * num_outputs],
                &lids,
                tree_probs,
                num_outputs,
            );
            lr += 8;
            row_off += stride8;
        }
        while lr < tile_rows {
            let row = &tile_data[row_off..row_off + n_cols];
            // SAFETY: Caller guarantees every materialized `arr.features[1..64] < n_cols`.
            let slot = unsafe { eval_1_slot::<MIXED_DEF>(arr, row) };
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< nodes.len()`.
            let leaf = unsafe {
                finish_f32_1_leaf_node_from_internal::<TAIL_CMP>(
                    nodes,
                    cont_nodes[slot] as usize,
                    row.as_ptr(),
                )
            };
            acc_shared_probs_1(
                &mut tile_out[lr * num_outputs..(lr + 1) * num_outputs],
                leaf.right_child_or_leaf_id,
                tree_probs,
                num_outputs,
            );
            lr += 1;
            row_off += n_cols;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_hybrid_mostly_dense_shared<const MIXED_DEF: bool, const TAIL_CMP: u8>(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        nodes: &[TreeNode],
        tree_probs: &[f64],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
    ) {
        let tile_rows = tile_out.len() / num_outputs;
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let tile_ptr = tile_data.as_ptr();
        let stride8 = 8 * n_cols;
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));
        let mut slots_a = [0u32; 8];
        let mut slots_b = [0u32; 8];

        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr + 16 <= tile_rows {
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_a = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_b = unsafe { tile_ptr.add(row_off + stride8) };
            // SAFETY: `base_a` and `base_b` each cover `8 * n_cols <= i32::MAX` elements.
            let (la, lb) =
                unsafe { eval_16_leaves::<6, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            store_u32x8(&mut slots_b, lb);

            let lids_a = if !any_cont_u32x8(cont_mask, &slots_a) {
                slots_a.map(|slot| slot_lids[slot as usize])
            } else {
                // SAFETY: `base_a` covers `8 * n_cols` live `f32` elements inside `tile_data`.
                let ptrs_a = unsafe { contiguous_row_ptrs8(base_a, n_cols) };
                let nodes_a: [usize; 8] =
                    core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
                // SAFETY: Every `cont_nodes[0..64]` is a validated leaf or internal node `< nodes.len()`.
                let leaves_a = unsafe {
                    finish_f32_8_leaf_nodes_rows::<TAIL_CMP, false>(nodes, nodes_a, ptrs_a)
                };
                leaves_a.map(|n| n.right_child_or_leaf_id)
            };
            acc_shared_probs_8(
                &mut tile_out[lr * num_outputs..(lr + 8) * num_outputs],
                &lids_a,
                tree_probs,
                num_outputs,
            );

            let lids_b = if !any_cont_u32x8(cont_mask, &slots_b) {
                slots_b.map(|slot| slot_lids[slot as usize])
            } else {
                // SAFETY: `base_b` covers `8 * n_cols` live `f32` elements inside `tile_data`.
                let ptrs_b = unsafe { contiguous_row_ptrs8(base_b, n_cols) };
                let nodes_b: [usize; 8] =
                    core::array::from_fn(|k| cont_nodes[slots_b[k] as usize] as usize);
                // SAFETY: Every `cont_nodes[0..64]` is a validated leaf or internal node `< nodes.len()`.
                let leaves_b = unsafe {
                    finish_f32_8_leaf_nodes_rows::<TAIL_CMP, false>(nodes, nodes_b, ptrs_b)
                };
                leaves_b.map(|n| n.right_child_or_leaf_id)
            };
            acc_shared_probs_8(
                &mut tile_out[(lr + 8) * num_outputs..(lr + 16) * num_outputs],
                &lids_b,
                tree_probs,
                num_outputs,
            );

            lr += 16;
            row_off += 16 * n_cols;
        }
        if lr + 8 <= tile_rows {
            // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
            let base = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `base` covers `8 * n_cols <= i32::MAX` elements.
            let la = unsafe { eval_8_leaves::<6, MIXED_DEF>(arr, base, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            let lids = if !any_cont_u32x8(cont_mask, &slots_a) {
                slots_a.map(|slot| slot_lids[slot as usize])
            } else {
                // SAFETY: `base` covers `8 * n_cols` live `f32` elements inside `tile_data`.
                let ptrs = unsafe { contiguous_row_ptrs8(base, n_cols) };
                let node_ids: [usize; 8] =
                    core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
                // SAFETY: Every `cont_nodes[0..64]` is a validated leaf or internal node `< nodes.len()`.
                let leaves = unsafe {
                    finish_f32_8_leaf_nodes_rows::<TAIL_CMP, false>(nodes, node_ids, ptrs)
                };
                leaves.map(|n| n.right_child_or_leaf_id)
            };
            acc_shared_probs_8(
                &mut tile_out[lr * num_outputs..(lr + 8) * num_outputs],
                &lids,
                tree_probs,
                num_outputs,
            );
            lr += 8;
            row_off += stride8;
        }
        while lr < tile_rows {
            let row = &tile_data[row_off..row_off + n_cols];
            // SAFETY: Caller guarantees every materialized `arr.features[1..64] < n_cols`.
            let slot = unsafe { eval_1_slot::<MIXED_DEF>(arr, row) };
            let lid = if ((cont_mask >> slot) & 1) == 0 {
                slot_lids[slot]
            } else {
                // SAFETY: Set bit of `cont_mask` guarantees `cont_nodes[slot]` is internal `< nodes.len()`.
                let leaf = unsafe {
                    finish_f32_1_leaf_node_from_internal::<TAIL_CMP>(
                        nodes,
                        cont_nodes[slot] as usize,
                        row.as_ptr(),
                    )
                };
                leaf.right_child_or_leaf_id
            };
            acc_shared_probs_1(
                &mut tile_out[lr * num_outputs..(lr + 1) * num_outputs],
                lid,
                tree_probs,
                num_outputs,
            );
            lr += 1;
            row_off += n_cols;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_hybrid_sparse_shared<const MIXED_DEF: bool, const TAIL_CMP: u8>(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        nodes: &[TreeNode],
        tree_probs: &[f64],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
        tile_lids: &mut [u32; HYBRID_SUB_TILE],
        tail_rows: &mut [u16; HYBRID_SUB_TILE],
        tail_nodes: &mut [u32; HYBRID_SUB_TILE],
    ) {
        let tile_rows = tile_out.len() / num_outputs;
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));

        let mut sub_off = 0usize;
        while sub_off < tile_rows {
            let sub_len = (tile_rows - sub_off).min(HYBRID_SUB_TILE);
            let sub_data = &tile_data[sub_off * n_cols..(sub_off + sub_len) * n_cols];
            // SAFETY: `sub_len <= HYBRID_SUB_TILE`, `sub_data.len() == sub_len * n_cols`, and
            // caller guarantees AVX2 support and validated tree/feature bounds.
            unsafe {
                eval_hybrid_subtile_lids::<MIXED_DEF, TAIL_CMP>(
                    arr,
                    cont_nodes,
                    slot_lids,
                    cont_mask,
                    nodes,
                    sub_data,
                    n_cols,
                    sub_len,
                    row_offsets,
                    elem0,
                    tile_lids,
                    tail_rows,
                    tail_nodes,
                );
            }
            for (row_out, &lid) in tile_out
                [sub_off * num_outputs..(sub_off + sub_len) * num_outputs]
                .chunks_exact_mut(num_outputs)
                .zip(&tile_lids[..sub_len])
            {
                acc_shared_probs_1(row_out, lid, tree_probs, num_outputs);
            }
            sub_off += sub_len;
        }
    }

    type HybridDenseSharedF32Fn = unsafe fn(
        &FlatArrayTreeF32,
        &[u32; ARRAY_TREE_MAX_LEAVES],
        &[TreeNode],
        &[f64],
        &[f32],
        usize,
        usize,
        &mut [f64],
        usize,
    );
    type HybridMostlyDenseSharedF32Fn = unsafe fn(
        &FlatArrayTreeF32,
        &[u32; ARRAY_TREE_MAX_LEAVES],
        &[u32; ARRAY_TREE_MAX_LEAVES],
        u64,
        &[TreeNode],
        &[f64],
        &[f32],
        usize,
        usize,
        &mut [f64],
        usize,
    );
    type HybridSparseSharedF32Fn = unsafe fn(
        &FlatArrayTreeF32,
        &[u32; ARRAY_TREE_MAX_LEAVES],
        &[u32; ARRAY_TREE_MAX_LEAVES],
        u64,
        &[TreeNode],
        &[f64],
        &[f32],
        usize,
        usize,
        &mut [f64],
        usize,
        &mut [u32; HYBRID_SUB_TILE],
        &mut [u16; HYBRID_SUB_TILE],
        &mut [u32; HYBRID_SUB_TILE],
    );

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_loaded_hybrid_shared(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        any_default_right: bool,
        tail_cmp_mode: u8,
        nodes: &[TreeNode],
        tree_probs: &[f64],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
        tile_lids: &mut [u32; HYBRID_SUB_TILE],
        tail_rows: &mut [u16; HYBRID_SUB_TILE],
        tail_nodes: &mut [u32; HYBRID_SUB_TILE],
    ) {
        assert!(
            std::arch::is_x86_feature_detected!("avx2"),
            "AVX2 dispatch invoked without CPU support"
        );
        if cont_mask == u64::MAX {
            let eval_fn: HybridDenseSharedF32Fn = match (any_default_right, tail_cmp_mode) {
                (false, NUM_CMP_LE) => eval_hybrid_dense_shared::<false, NUM_CMP_LE>,
                (true, NUM_CMP_LE) => eval_hybrid_dense_shared::<true, NUM_CMP_LE>,
                (false, NUM_CMP_LT) => eval_hybrid_dense_shared::<false, NUM_CMP_LT>,
                (true, NUM_CMP_LT) => eval_hybrid_dense_shared::<true, NUM_CMP_LT>,
                (false, _) => eval_hybrid_dense_shared::<false, NUM_CMP_MIXED>,
                (true, _) => eval_hybrid_dense_shared::<true, NUM_CMP_MIXED>,
            };
            // SAFETY: Preceding `assert!` verified AVX2 support, caller verified row/feature/table
            // bounds and `8 * n_cols <= i32::MAX`, and `cont_mask == u64::MAX`.
            unsafe {
                eval_fn(
                    arr,
                    cont_nodes,
                    nodes,
                    tree_probs,
                    data,
                    n_cols,
                    row_start,
                    tile_out,
                    num_outputs,
                );
            }
        } else if cont_mask.count_ones() >= HYBRID_DENSE_FRONTIER_MIN_SLOTS {
            let eval_fn: HybridMostlyDenseSharedF32Fn = match (any_default_right, tail_cmp_mode) {
                (false, NUM_CMP_LE) => eval_hybrid_mostly_dense_shared::<false, NUM_CMP_LE>,
                (true, NUM_CMP_LE) => eval_hybrid_mostly_dense_shared::<true, NUM_CMP_LE>,
                (false, NUM_CMP_LT) => eval_hybrid_mostly_dense_shared::<false, NUM_CMP_LT>,
                (true, NUM_CMP_LT) => eval_hybrid_mostly_dense_shared::<true, NUM_CMP_LT>,
                (false, _) => eval_hybrid_mostly_dense_shared::<false, NUM_CMP_MIXED>,
                (true, _) => eval_hybrid_mostly_dense_shared::<true, NUM_CMP_MIXED>,
            };
            // SAFETY: Preceding `assert!` verified AVX2 support, caller verified row/feature/table
            // bounds and `8 * n_cols <= i32::MAX`, and `(arr, cont_nodes, slot_lids)` were populated.
            unsafe {
                eval_fn(
                    arr,
                    cont_nodes,
                    slot_lids,
                    cont_mask,
                    nodes,
                    tree_probs,
                    data,
                    n_cols,
                    row_start,
                    tile_out,
                    num_outputs,
                );
            }
        } else {
            let eval_fn: HybridSparseSharedF32Fn = match (any_default_right, tail_cmp_mode) {
                (false, NUM_CMP_LE) => eval_hybrid_sparse_shared::<false, NUM_CMP_LE>,
                (true, NUM_CMP_LE) => eval_hybrid_sparse_shared::<true, NUM_CMP_LE>,
                (false, NUM_CMP_LT) => eval_hybrid_sparse_shared::<false, NUM_CMP_LT>,
                (true, NUM_CMP_LT) => eval_hybrid_sparse_shared::<true, NUM_CMP_LT>,
                (false, _) => eval_hybrid_sparse_shared::<false, NUM_CMP_MIXED>,
                (true, _) => eval_hybrid_sparse_shared::<true, NUM_CMP_MIXED>,
            };
            // SAFETY: Preceding `assert!` verified AVX2 support, caller verified row/feature/table
            // bounds and `8 * n_cols <= i32::MAX`, and `(arr, cont_nodes, slot_lids)` were populated.
            unsafe {
                eval_fn(
                    arr,
                    cont_nodes,
                    slot_lids,
                    cont_mask,
                    nodes,
                    tree_probs,
                    data,
                    n_cols,
                    row_start,
                    tile_out,
                    num_outputs,
                    tile_lids,
                    tail_rows,
                    tail_nodes,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn dispatch_hybrid_shared(
        scratch: &mut ArrayTreeScratch,
        nodes: &[TreeNode],
        tail_cmp_mode: u8,
        tree_probs: &[f64],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
    ) {
        let (cont_mask, any_default_right) = scratch.load_from_flat_tree_hybrid_f32(nodes);
        let cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES] = scratch.src_nodes
            [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES]
            .try_into()
            .expect("depth-6 continuation slice has exact length ARRAY_TREE_MAX_LEAVES");
        populate_slot_leaf_ids_hybrid(nodes, cont_mask, cont_nodes, &mut scratch.slot_lids);
        eval_loaded_hybrid_shared(
            &scratch.tree_f32,
            cont_nodes,
            &scratch.slot_lids,
            cont_mask,
            any_default_right,
            tail_cmp_mode,
            nodes,
            tree_probs,
            data,
            n_cols,
            row_start,
            tile_out,
            num_outputs,
            &mut scratch.tile_lids,
            &mut scratch.tail_rows,
            &mut scratch.tail_nodes,
        );
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_hybrid_dense_compact_leaf_ids<const MIXED_DEF: bool, const NO_NAN: bool>(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        compact: &[CompactNodeF32],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        chunk_leaves: &mut [u32],
        num_trees: usize,
        tree_col: usize,
    ) {
        let chunk_rows = chunk_leaves.len() / num_trees;
        let tile_data = &data[row_start * n_cols..(row_start + chunk_rows) * n_cols];
        let tile_ptr = tile_data.as_ptr();
        let stride8 = 8 * n_cols;
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));
        let mut slots_a = [0u32; 8];
        let mut slots_b = [0u32; 8];

        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr + 16 <= chunk_rows {
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_a = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_b = unsafe { tile_ptr.add(row_off + stride8) };
            // SAFETY: `base_a` and `base_b` each cover `8 * n_cols <= i32::MAX` elements.
            let (la, lb) =
                unsafe { eval_16_leaves::<6, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            store_u32x8(&mut slots_b, lb);

            // SAFETY: `base_a` covers `8 * n_cols` live `f32` elements inside `tile_data`.
            let ptrs_a = unsafe { contiguous_row_ptrs8(base_a, n_cols) };
            let nodes_a: [usize; 8] =
                core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< compact.len()`.
            let lids_a =
                unsafe { finish_compact_8_leaf_ids::<NO_NAN, true>(compact, nodes_a, ptrs_a) };
            for (k, &lid) in lids_a.iter().enumerate() {
                chunk_leaves[(lr + k) * num_trees + tree_col] = lid;
            }

            // SAFETY: `base_b` covers `8 * n_cols` live `f32` elements inside `tile_data`.
            let ptrs_b = unsafe { contiguous_row_ptrs8(base_b, n_cols) };
            let nodes_b: [usize; 8] =
                core::array::from_fn(|k| cont_nodes[slots_b[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< compact.len()`.
            let lids_b =
                unsafe { finish_compact_8_leaf_ids::<NO_NAN, true>(compact, nodes_b, ptrs_b) };
            for (k, &lid) in lids_b.iter().enumerate() {
                chunk_leaves[(lr + 8 + k) * num_trees + tree_col] = lid;
            }

            lr += 16;
            row_off += 16 * n_cols;
        }
        if lr + 8 <= chunk_rows {
            // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
            let base = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `base` covers `8 * n_cols <= i32::MAX` elements.
            let la = unsafe { eval_8_leaves::<6, MIXED_DEF>(arr, base, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            // SAFETY: `base` covers `8 * n_cols` live `f32` elements inside `tile_data`.
            let ptrs = unsafe { contiguous_row_ptrs8(base, n_cols) };
            let node_ids: [usize; 8] =
                core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< compact.len()`.
            let lids =
                unsafe { finish_compact_8_leaf_ids::<NO_NAN, true>(compact, node_ids, ptrs) };
            for (k, &lid) in lids.iter().enumerate() {
                chunk_leaves[(lr + k) * num_trees + tree_col] = lid;
            }
            lr += 8;
            row_off += stride8;
        }
        while lr < chunk_rows {
            let row = &tile_data[row_off..row_off + n_cols];
            // SAFETY: Caller guarantees every materialized `arr.features[1..64] < n_cols`.
            let slot = unsafe { eval_1_slot::<MIXED_DEF>(arr, row) };
            // SAFETY: Every `cont_nodes[0..64]` is a validated internal node `< compact.len()`.
            let lid = unsafe {
                finish_compact_1_leaf_id::<NO_NAN>(compact, cont_nodes[slot] as usize, row.as_ptr())
            };
            chunk_leaves[lr * num_trees + tree_col] = lid;
            lr += 1;
            row_off += n_cols;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_hybrid_mostly_dense_compact_leaf_ids<
        const MIXED_DEF: bool,
        const NO_NAN: bool,
    >(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        compact: &[CompactNodeF32],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        chunk_leaves: &mut [u32],
        num_trees: usize,
        tree_col: usize,
    ) {
        let chunk_rows = chunk_leaves.len() / num_trees;
        let tile_data = &data[row_start * n_cols..(row_start + chunk_rows) * n_cols];
        let tile_ptr = tile_data.as_ptr();
        let stride8 = 8 * n_cols;
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));
        let mut slots_a = [0u32; 8];
        let mut slots_b = [0u32; 8];

        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr + 16 <= chunk_rows {
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_a = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_b = unsafe { tile_ptr.add(row_off + stride8) };
            // SAFETY: `base_a` and `base_b` each cover `8 * n_cols <= i32::MAX` elements.
            let (la, lb) =
                unsafe { eval_16_leaves::<6, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            store_u32x8(&mut slots_b, lb);

            if !any_cont_u32x8(cont_mask, &slots_a) {
                for (k, &s_idx) in slots_a.iter().enumerate() {
                    chunk_leaves[(lr + k) * num_trees + tree_col] = slot_lids[s_idx as usize];
                }
            } else {
                // SAFETY: `base_a` covers `8 * n_cols` live `f32` elements inside `tile_data`.
                let ptrs_a = unsafe { contiguous_row_ptrs8(base_a, n_cols) };
                let nodes_a: [usize; 8] =
                    core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
                // SAFETY: Every `cont_nodes[0..64]` is a validated node `< compact.len()`.
                let lids_a =
                    unsafe { finish_compact_8_leaf_ids::<NO_NAN, false>(compact, nodes_a, ptrs_a) };
                for (k, &lid) in lids_a.iter().enumerate() {
                    chunk_leaves[(lr + k) * num_trees + tree_col] = lid;
                }
            }

            if !any_cont_u32x8(cont_mask, &slots_b) {
                for (k, &s_idx) in slots_b.iter().enumerate() {
                    chunk_leaves[(lr + 8 + k) * num_trees + tree_col] = slot_lids[s_idx as usize];
                }
            } else {
                // SAFETY: `base_b` covers `8 * n_cols` live `f32` elements inside `tile_data`.
                let ptrs_b = unsafe { contiguous_row_ptrs8(base_b, n_cols) };
                let nodes_b: [usize; 8] =
                    core::array::from_fn(|k| cont_nodes[slots_b[k] as usize] as usize);
                // SAFETY: Every `cont_nodes[0..64]` is a validated node `< compact.len()`.
                let lids_b =
                    unsafe { finish_compact_8_leaf_ids::<NO_NAN, false>(compact, nodes_b, ptrs_b) };
                for (k, &lid) in lids_b.iter().enumerate() {
                    chunk_leaves[(lr + 8 + k) * num_trees + tree_col] = lid;
                }
            }

            lr += 16;
            row_off += 16 * n_cols;
        }
        if lr + 8 <= chunk_rows {
            // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
            let base = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `base` covers `8 * n_cols <= i32::MAX` elements.
            let la = unsafe { eval_8_leaves::<6, MIXED_DEF>(arr, base, row_offsets, elem0) };
            store_u32x8(&mut slots_a, la);
            if !any_cont_u32x8(cont_mask, &slots_a) {
                for (k, &s_idx) in slots_a.iter().enumerate() {
                    chunk_leaves[(lr + k) * num_trees + tree_col] = slot_lids[s_idx as usize];
                }
            } else {
                // SAFETY: `base` covers `8 * n_cols` live `f32` elements inside `tile_data`.
                let ptrs = unsafe { contiguous_row_ptrs8(base, n_cols) };
                let node_ids: [usize; 8] =
                    core::array::from_fn(|k| cont_nodes[slots_a[k] as usize] as usize);
                // SAFETY: Every `cont_nodes[0..64]` is a validated node `< compact.len()`.
                let lids =
                    unsafe { finish_compact_8_leaf_ids::<NO_NAN, false>(compact, node_ids, ptrs) };
                for (k, &lid) in lids.iter().enumerate() {
                    chunk_leaves[(lr + k) * num_trees + tree_col] = lid;
                }
            }
            lr += 8;
            row_off += stride8;
        }
        while lr < chunk_rows {
            let row = &tile_data[row_off..row_off + n_cols];
            // SAFETY: Caller guarantees every materialized `arr.features[1..64] < n_cols`.
            let slot = unsafe { eval_1_slot::<MIXED_DEF>(arr, row) };
            let lid = if ((cont_mask >> slot) & 1) == 0 {
                slot_lids[slot]
            } else {
                // SAFETY: Set bit in `cont_mask` guarantees `cont_nodes[slot]` is internal `< compact.len()`.
                unsafe {
                    finish_compact_1_leaf_id::<NO_NAN>(
                        compact,
                        cont_nodes[slot] as usize,
                        row.as_ptr(),
                    )
                }
            };
            chunk_leaves[lr * num_trees + tree_col] = lid;
            lr += 1;
            row_off += n_cols;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_hybrid_sparse_compact_leaf_ids<const MIXED_DEF: bool, const NO_NAN: bool>(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        compact: &[CompactNodeF32],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        chunk_leaves: &mut [u32],
        num_trees: usize,
        tree_col: usize,
        tile_lids: &mut [u32; HYBRID_SUB_TILE],
        tail_rows: &mut [u16; HYBRID_SUB_TILE],
        tail_nodes: &mut [u32; HYBRID_SUB_TILE],
    ) {
        const MASK: usize = HYBRID_SUB_TILE - 1;
        let chunk_rows = chunk_leaves.len() / num_trees;
        let tile_data = &data[row_start * n_cols..(row_start + chunk_rows) * n_cols];
        let stride8 = 8 * n_cols;
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));
        let lid_ptr = slot_lids.as_ptr().cast::<i32>();
        let mut slots_a = [0u32; 8];
        let mut slots_b = [0u32; 8];

        let mut sub_off = 0usize;
        while sub_off < chunk_rows {
            let sub_len = (chunk_rows - sub_off).min(HYBRID_SUB_TILE);
            let sub_data = &tile_data[sub_off * n_cols..(sub_off + sub_len) * n_cols];
            let sub_ptr = sub_data.as_ptr();
            let mut tail_count = 0usize;
            let mut lr = 0usize;
            let mut row_off = 0usize;

            while lr + 16 <= sub_len {
                // SAFETY: `row_off + 16 * n_cols <= sub_data.len()`.
                let base_a = unsafe { sub_ptr.add(row_off) };
                // SAFETY: `row_off + 16 * n_cols <= sub_data.len()`.
                let base_b = unsafe { sub_ptr.add(row_off + stride8) };
                // SAFETY: `base_a` and `base_b` each cover `8 * n_cols <= i32::MAX` elements.
                let (la, lb) = unsafe {
                    eval_16_leaves::<6, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0)
                };
                store_u32x8(&mut slots_a, la);
                store_u32x8(&mut slots_b, lb);

                if !any_cont_u32x8(cont_mask, &slots_a) {
                    // SAFETY: Every lane in `la` is masked to `0..64`.
                    let ga = unsafe { gather_u32(lid_ptr, la) };
                    store_u32x8((&mut tile_lids[lr..lr + 8]).try_into().unwrap(), ga);
                } else {
                    for (lane, &s_idx) in slots_a.iter().enumerate() {
                        let slot = s_idx as usize;
                        tile_lids[lr + lane] = slot_lids[slot];
                        let is_cont = ((cont_mask >> slot) & 1) as usize;
                        tail_rows[tail_count & MASK] = (lr + lane) as u16;
                        tail_nodes[tail_count & MASK] = cont_nodes[slot];
                        tail_count += is_cont;
                    }
                }
                if !any_cont_u32x8(cont_mask, &slots_b) {
                    // SAFETY: Every lane in `lb` is masked to `0..64`.
                    let gb = unsafe { gather_u32(lid_ptr, lb) };
                    store_u32x8((&mut tile_lids[lr + 8..lr + 16]).try_into().unwrap(), gb);
                } else {
                    for (lane, &s_idx) in slots_b.iter().enumerate() {
                        let slot = s_idx as usize;
                        tile_lids[lr + 8 + lane] = slot_lids[slot];
                        let is_cont = ((cont_mask >> slot) & 1) as usize;
                        tail_rows[tail_count & MASK] = (lr + 8 + lane) as u16;
                        tail_nodes[tail_count & MASK] = cont_nodes[slot];
                        tail_count += is_cont;
                    }
                }
                lr += 16;
                row_off += 16 * n_cols;
            }
            if lr + 8 <= sub_len {
                // SAFETY: `row_off + 8 * n_cols <= sub_data.len()`.
                let base = unsafe { sub_ptr.add(row_off) };
                // SAFETY: `base` covers `8 * n_cols <= i32::MAX` elements.
                let la = unsafe { eval_8_leaves::<6, MIXED_DEF>(arr, base, row_offsets, elem0) };
                store_u32x8(&mut slots_a, la);
                if !any_cont_u32x8(cont_mask, &slots_a) {
                    // SAFETY: Every lane in `la` is masked to `0..64`.
                    let ga = unsafe { gather_u32(lid_ptr, la) };
                    store_u32x8((&mut tile_lids[lr..lr + 8]).try_into().unwrap(), ga);
                } else {
                    for (lane, &s_idx) in slots_a.iter().enumerate() {
                        let slot = s_idx as usize;
                        tile_lids[lr + lane] = slot_lids[slot];
                        let is_cont = ((cont_mask >> slot) & 1) as usize;
                        tail_rows[tail_count & MASK] = (lr + lane) as u16;
                        tail_nodes[tail_count & MASK] = cont_nodes[slot];
                        tail_count += is_cont;
                    }
                }
                lr += 8;
                row_off += stride8;
            }
            while lr < sub_len {
                let row = &sub_data[row_off..row_off + n_cols];
                // SAFETY: Caller guarantees every materialized `arr.features[1..64] < n_cols`.
                let slot = unsafe { eval_1_slot::<MIXED_DEF>(arr, row) };
                tile_lids[lr] = slot_lids[slot];
                let is_cont = ((cont_mask >> slot) & 1) as usize;
                tail_rows[tail_count & MASK] = lr as u16;
                tail_nodes[tail_count & MASK] = cont_nodes[slot];
                tail_count += is_cont;
                lr += 1;
                row_off += n_cols;
            }

            let mut ti = 0usize;
            while ti + 8 <= tail_count {
                let local_rows: [usize; 8] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
                let node_ids: [usize; 8] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
                let row_ptrs: [*const f32; 8] = core::array::from_fn(|k| {
                    // SAFETY: Every compacted `local_rows[k] < sub_len`.
                    unsafe { sub_ptr.add(local_rows[k] * n_cols) }
                });
                // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< compact.len()`.
                let lids = unsafe {
                    finish_compact_8_leaf_ids::<NO_NAN, true>(compact, node_ids, row_ptrs)
                };
                for k in 0..8 {
                    tile_lids[local_rows[k] & MASK] = lids[k];
                }
                ti += 8;
            }
            if ti + 4 <= tail_count {
                let local_rows: [usize; 4] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
                let node_ids: [usize; 4] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
                let row_ptrs: [*const f32; 4] = core::array::from_fn(|k| {
                    // SAFETY: Every compacted `local_rows[k] < sub_len`.
                    unsafe { sub_ptr.add(local_rows[k] * n_cols) }
                });
                // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< compact.len()`.
                let lids = unsafe {
                    finish_compact_4_leaf_ids::<NO_NAN, true>(compact, node_ids, row_ptrs)
                };
                for k in 0..4 {
                    tile_lids[local_rows[k] & MASK] = lids[k];
                }
                ti += 4;
            }
            while ti < tail_count {
                let r = tail_rows[ti] as usize;
                // SAFETY: `r < sub_len`.
                let row_ptr = unsafe { sub_ptr.add(r * n_cols) };
                // SAFETY: `tail_nodes[ti]` is a validated internal node `< compact.len()`.
                let lid = unsafe {
                    finish_compact_1_leaf_id::<NO_NAN>(compact, tail_nodes[ti] as usize, row_ptr)
                };
                tile_lids[r & MASK] = lid;
                ti += 1;
            }
            for (i, &lid) in tile_lids[..sub_len].iter().enumerate() {
                chunk_leaves[(sub_off + i) * num_trees + tree_col] = lid;
            }
            sub_off += sub_len;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_hybrid_sparse_treenode_leaf_ids<
        const MIXED_DEF: bool,
        const TAIL_CMP: u8,
        const NO_NAN: bool,
    >(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        nodes: &[TreeNode],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        chunk_leaves: &mut [u32],
        num_trees: usize,
        tree_col: usize,
        tile_lids: &mut [u32; HYBRID_SUB_TILE],
        tail_rows: &mut [u16; HYBRID_SUB_TILE],
        tail_nodes: &mut [u32; HYBRID_SUB_TILE],
    ) {
        const MASK: usize = HYBRID_SUB_TILE - 1;
        let chunk_rows = chunk_leaves.len() / num_trees;
        let tile_data = &data[row_start * n_cols..(row_start + chunk_rows) * n_cols];
        let stride8 = 8 * n_cols;
        let s = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, s, 2 * s, 3 * s, 4 * s, 5 * s, 6 * s, 7 * s);
        let elem0 = _mm256_add_epi32(row_offsets, _mm256_set1_epi32(arr.features[1] as i32));
        let lid_ptr = slot_lids.as_ptr().cast::<i32>();
        let mut slots_a = [0u32; 8];
        let mut slots_b = [0u32; 8];

        let mut sub_off = 0usize;
        while sub_off < chunk_rows {
            let sub_len = (chunk_rows - sub_off).min(HYBRID_SUB_TILE);
            let sub_data = &tile_data[sub_off * n_cols..(sub_off + sub_len) * n_cols];
            let sub_ptr = sub_data.as_ptr();
            let mut tail_count = 0usize;
            let mut lr = 0usize;
            let mut row_off = 0usize;

            while lr + 16 <= sub_len {
                // SAFETY: `row_off + 16 * n_cols <= sub_data.len()`.
                let base_a = unsafe { sub_ptr.add(row_off) };
                // SAFETY: `row_off + 16 * n_cols <= sub_data.len()`.
                let base_b = unsafe { sub_ptr.add(row_off + stride8) };
                // SAFETY: `base_a` and `base_b` each cover `8 * n_cols <= i32::MAX` elements.
                let (la, lb) = unsafe {
                    eval_16_leaves::<6, MIXED_DEF>(arr, base_a, base_b, row_offsets, elem0)
                };
                store_u32x8(&mut slots_a, la);
                store_u32x8(&mut slots_b, lb);

                if !any_cont_u32x8(cont_mask, &slots_a) {
                    // SAFETY: Every lane in `la` is masked to `0..64`.
                    let ga = unsafe { gather_u32(lid_ptr, la) };
                    store_u32x8((&mut tile_lids[lr..lr + 8]).try_into().unwrap(), ga);
                } else {
                    for (lane, &s_idx) in slots_a.iter().enumerate() {
                        let slot = s_idx as usize;
                        tile_lids[lr + lane] = slot_lids[slot];
                        let is_cont = ((cont_mask >> slot) & 1) as usize;
                        tail_rows[tail_count & MASK] = (lr + lane) as u16;
                        tail_nodes[tail_count & MASK] = cont_nodes[slot];
                        tail_count += is_cont;
                    }
                }
                if !any_cont_u32x8(cont_mask, &slots_b) {
                    // SAFETY: Every lane in `lb` is masked to `0..64`.
                    let gb = unsafe { gather_u32(lid_ptr, lb) };
                    store_u32x8((&mut tile_lids[lr + 8..lr + 16]).try_into().unwrap(), gb);
                } else {
                    for (lane, &s_idx) in slots_b.iter().enumerate() {
                        let slot = s_idx as usize;
                        tile_lids[lr + 8 + lane] = slot_lids[slot];
                        let is_cont = ((cont_mask >> slot) & 1) as usize;
                        tail_rows[tail_count & MASK] = (lr + 8 + lane) as u16;
                        tail_nodes[tail_count & MASK] = cont_nodes[slot];
                        tail_count += is_cont;
                    }
                }
                lr += 16;
                row_off += 16 * n_cols;
            }
            if lr + 8 <= sub_len {
                // SAFETY: `row_off + 8 * n_cols <= sub_data.len()`.
                let base = unsafe { sub_ptr.add(row_off) };
                // SAFETY: `base` covers `8 * n_cols <= i32::MAX` elements.
                let la = unsafe { eval_8_leaves::<6, MIXED_DEF>(arr, base, row_offsets, elem0) };
                store_u32x8(&mut slots_a, la);
                if !any_cont_u32x8(cont_mask, &slots_a) {
                    // SAFETY: Every lane in `la` is masked to `0..64`.
                    let ga = unsafe { gather_u32(lid_ptr, la) };
                    store_u32x8((&mut tile_lids[lr..lr + 8]).try_into().unwrap(), ga);
                } else {
                    for (lane, &s_idx) in slots_a.iter().enumerate() {
                        let slot = s_idx as usize;
                        tile_lids[lr + lane] = slot_lids[slot];
                        let is_cont = ((cont_mask >> slot) & 1) as usize;
                        tail_rows[tail_count & MASK] = (lr + lane) as u16;
                        tail_nodes[tail_count & MASK] = cont_nodes[slot];
                        tail_count += is_cont;
                    }
                }
                lr += 8;
                row_off += stride8;
            }
            while lr < sub_len {
                let row = &sub_data[row_off..row_off + n_cols];
                // SAFETY: Caller guarantees every materialized `arr.features[1..64] < n_cols`.
                let slot = unsafe { eval_1_slot::<MIXED_DEF>(arr, row) };
                tile_lids[lr] = slot_lids[slot];
                let is_cont = ((cont_mask >> slot) & 1) as usize;
                tail_rows[tail_count & MASK] = lr as u16;
                tail_nodes[tail_count & MASK] = cont_nodes[slot];
                tail_count += is_cont;
                lr += 1;
                row_off += n_cols;
            }

            let mut ti = 0usize;
            while ti + 8 <= tail_count {
                let local_rows: [usize; 8] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
                let node_ids: [usize; 8] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
                let row_ptrs: [*const f32; 8] = core::array::from_fn(|k| {
                    // SAFETY: Every compacted `local_rows[k] < sub_len`.
                    unsafe { sub_ptr.add(local_rows[k] * n_cols) }
                });
                // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< nodes.len()`.
                let leaves = unsafe {
                    finish_f32_8_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(
                        nodes, node_ids, row_ptrs,
                    )
                };
                for k in 0..8 {
                    tile_lids[local_rows[k] & MASK] = leaves[k].leaf_id();
                }
                ti += 8;
            }
            if ti + 4 <= tail_count {
                let local_rows: [usize; 4] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
                let node_ids: [usize; 4] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
                let row_ptrs: [*const f32; 4] = core::array::from_fn(|k| {
                    // SAFETY: Every compacted `local_rows[k] < sub_len`.
                    unsafe { sub_ptr.add(local_rows[k] * n_cols) }
                });
                // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< nodes.len()`.
                let leaves = unsafe {
                    finish_f32_4_leaf_nodes_rows_mode::<TAIL_CMP, true, NO_NAN>(
                        nodes, node_ids, row_ptrs,
                    )
                };
                for k in 0..4 {
                    tile_lids[local_rows[k] & MASK] = leaves[k].leaf_id();
                }
                ti += 4;
            }
            while ti < tail_count {
                let r = tail_rows[ti] as usize;
                // SAFETY: `r < sub_len`.
                let row_ptr = unsafe { sub_ptr.add(r * n_cols) };
                // SAFETY: `tail_nodes[ti]` is a validated internal node `< nodes.len()`.
                let leaf = unsafe {
                    finish_f32_1_leaf_node_from_internal_mode::<TAIL_CMP, NO_NAN>(
                        nodes,
                        tail_nodes[ti] as usize,
                        row_ptr,
                    )
                };
                tile_lids[r & MASK] = leaf.leaf_id();
                ti += 1;
            }
            for (i, &lid) in tile_lids[..sub_len].iter().enumerate() {
                chunk_leaves[(sub_off + i) * num_trees + tree_col] = lid;
            }
            sub_off += sub_len;
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn eval_loaded_hybrid_compact_leaf_ids(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        any_default_right: bool,
        no_nan: bool,
        tail_cmp_mode: u8,
        nodes: &[TreeNode],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        chunk_leaves: &mut [u32],
        num_trees: usize,
        tree_col: usize,
        tile_lids: &mut [u32; HYBRID_SUB_TILE],
        tail_rows: &mut [u16; HYBRID_SUB_TILE],
        tail_nodes: &mut [u32; HYBRID_SUB_TILE],
    ) {
        let mut buf = [MaybeUninit::<CompactNodeF32>::uninit(); COMPACT_DEEP_MAX_NODES];
        match tail_cmp_mode {
            NUM_CMP_LE => build_compact_leaf_id_nodes::<NUM_CMP_LE>(nodes, &mut buf),
            NUM_CMP_LT => build_compact_leaf_id_nodes::<NUM_CMP_LT>(nodes, &mut buf),
            _ => build_compact_leaf_id_nodes::<NUM_CMP_MIXED>(nodes, &mut buf),
        }
        // SAFETY: `build_compact_leaf_id_nodes` initialized `buf[0..nodes.len()]` completely.
        let compact = unsafe {
            core::slice::from_raw_parts(buf.as_ptr().cast::<CompactNodeF32>(), nodes.len())
        };
        let mixed_def = any_default_right && !no_nan;
        if cont_mask == u64::MAX {
            match (mixed_def, no_nan) {
                // SAFETY: Caller asserted AVX2, row/feature bounds, and `no_nan` accuracy.
                (false, true) => unsafe {
                    eval_hybrid_dense_compact_leaf_ids::<false, true>(
                        arr,
                        cont_nodes,
                        compact,
                        data,
                        n_cols,
                        row_start,
                        chunk_leaves,
                        num_trees,
                        tree_col,
                    );
                },
                // SAFETY: Same contract.
                (false, false) => unsafe {
                    eval_hybrid_dense_compact_leaf_ids::<false, false>(
                        arr,
                        cont_nodes,
                        compact,
                        data,
                        n_cols,
                        row_start,
                        chunk_leaves,
                        num_trees,
                        tree_col,
                    );
                },
                // SAFETY: Same contract.
                (true, _) => unsafe {
                    eval_hybrid_dense_compact_leaf_ids::<true, false>(
                        arr,
                        cont_nodes,
                        compact,
                        data,
                        n_cols,
                        row_start,
                        chunk_leaves,
                        num_trees,
                        tree_col,
                    );
                },
            }
        } else if cont_mask.count_ones() >= HYBRID_DENSE_FRONTIER_MIN_SLOTS {
            match (mixed_def, no_nan) {
                // SAFETY: Caller asserted AVX2, row/feature bounds, and `no_nan` accuracy.
                (false, true) => unsafe {
                    eval_hybrid_mostly_dense_compact_leaf_ids::<false, true>(
                        arr,
                        cont_nodes,
                        slot_lids,
                        cont_mask,
                        compact,
                        data,
                        n_cols,
                        row_start,
                        chunk_leaves,
                        num_trees,
                        tree_col,
                    );
                },
                // SAFETY: Same contract.
                (false, false) => unsafe {
                    eval_hybrid_mostly_dense_compact_leaf_ids::<false, false>(
                        arr,
                        cont_nodes,
                        slot_lids,
                        cont_mask,
                        compact,
                        data,
                        n_cols,
                        row_start,
                        chunk_leaves,
                        num_trees,
                        tree_col,
                    );
                },
                // SAFETY: Same contract.
                (true, _) => unsafe {
                    eval_hybrid_mostly_dense_compact_leaf_ids::<true, false>(
                        arr,
                        cont_nodes,
                        slot_lids,
                        cont_mask,
                        compact,
                        data,
                        n_cols,
                        row_start,
                        chunk_leaves,
                        num_trees,
                        tree_col,
                    );
                },
            }
        } else {
            match (mixed_def, no_nan) {
                // SAFETY: Caller asserted AVX2, row/feature bounds, and `no_nan` accuracy.
                (false, true) => unsafe {
                    eval_hybrid_sparse_compact_leaf_ids::<false, true>(
                        arr,
                        cont_nodes,
                        slot_lids,
                        cont_mask,
                        compact,
                        data,
                        n_cols,
                        row_start,
                        chunk_leaves,
                        num_trees,
                        tree_col,
                        tile_lids,
                        tail_rows,
                        tail_nodes,
                    );
                },
                // SAFETY: Same contract.
                (false, false) => unsafe {
                    eval_hybrid_sparse_compact_leaf_ids::<false, false>(
                        arr,
                        cont_nodes,
                        slot_lids,
                        cont_mask,
                        compact,
                        data,
                        n_cols,
                        row_start,
                        chunk_leaves,
                        num_trees,
                        tree_col,
                        tile_lids,
                        tail_rows,
                        tail_nodes,
                    );
                },
                // SAFETY: Same contract.
                (true, _) => unsafe {
                    eval_hybrid_sparse_compact_leaf_ids::<true, false>(
                        arr,
                        cont_nodes,
                        slot_lids,
                        cont_mask,
                        compact,
                        data,
                        n_cols,
                        row_start,
                        chunk_leaves,
                        num_trees,
                        tree_col,
                        tile_lids,
                        tail_rows,
                        tail_nodes,
                    );
                },
            }
        }
    }

    type HybridSparseLeafIdsF32Fn = unsafe fn(
        &FlatArrayTreeF32,
        &[u32; ARRAY_TREE_MAX_LEAVES],
        &[u32; ARRAY_TREE_MAX_LEAVES],
        u64,
        &[TreeNode],
        &[f32],
        usize,
        usize,
        &mut [u32],
        usize,
        usize,
        &mut [u32; HYBRID_SUB_TILE],
        &mut [u16; HYBRID_SUB_TILE],
        &mut [u32; HYBRID_SUB_TILE],
    );

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_loaded_hybrid_leaf_ids(
        arr: &FlatArrayTreeF32,
        cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
        slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
        cont_mask: u64,
        any_default_right: bool,
        no_nan: bool,
        tail_cmp_mode: u8,
        tree_n_features: usize,
        nodes: &[TreeNode],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        chunk_leaves: &mut [u32],
        num_trees: usize,
        tree_col: usize,
        tile_lids: &mut [u32; HYBRID_SUB_TILE],
        tail_rows: &mut [u16; HYBRID_SUB_TILE],
        tail_nodes: &mut [u32; HYBRID_SUB_TILE],
    ) {
        assert!(
            std::arch::is_x86_feature_detected!("avx2"),
            "AVX2 dispatch invoked without CPU support"
        );
        assert!(
            num_trees >= 1 && tree_col < num_trees && chunk_leaves.len().is_multiple_of(num_trees)
        );
        assert!(n_cols <= (i32::MAX as usize) / 8);
        let chunk_rows = chunk_leaves.len() / num_trees;
        assert!(
            row_start
                .checked_add(chunk_rows)
                .and_then(|end| end.checked_mul(n_cols))
                .is_some_and(|n| n <= data.len())
        );
        if nodes.len() <= COMPACT_DEEP_MAX_NODES
            && tree_n_features <= (u16::MAX as usize) + 1
            && chunk_rows >= compact_deep_min_rows(nodes.len())
        {
            eval_loaded_hybrid_compact_leaf_ids(
                arr,
                cont_nodes,
                slot_lids,
                cont_mask,
                any_default_right,
                no_nan,
                tail_cmp_mode,
                nodes,
                data,
                n_cols,
                row_start,
                chunk_leaves,
                num_trees,
                tree_col,
                tile_lids,
                tail_rows,
                tail_nodes,
            );
            return;
        }
        let mixed_def = any_default_right && !no_nan;
        let eval_fn: HybridSparseLeafIdsF32Fn = match (mixed_def, tail_cmp_mode, no_nan) {
            (false, NUM_CMP_LE, true) => {
                eval_hybrid_sparse_treenode_leaf_ids::<false, NUM_CMP_LE, true>
            }
            (false, NUM_CMP_LE, false) => {
                eval_hybrid_sparse_treenode_leaf_ids::<false, NUM_CMP_LE, false>
            }
            (true, NUM_CMP_LE, _) => {
                eval_hybrid_sparse_treenode_leaf_ids::<true, NUM_CMP_LE, false>
            }
            (false, NUM_CMP_LT, true) => {
                eval_hybrid_sparse_treenode_leaf_ids::<false, NUM_CMP_LT, true>
            }
            (false, NUM_CMP_LT, false) => {
                eval_hybrid_sparse_treenode_leaf_ids::<false, NUM_CMP_LT, false>
            }
            (true, NUM_CMP_LT, _) => {
                eval_hybrid_sparse_treenode_leaf_ids::<true, NUM_CMP_LT, false>
            }
            (false, _, true) => eval_hybrid_sparse_treenode_leaf_ids::<false, NUM_CMP_MIXED, true>,
            (false, _, false) => {
                eval_hybrid_sparse_treenode_leaf_ids::<false, NUM_CMP_MIXED, false>
            }
            (true, _, _) => eval_hybrid_sparse_treenode_leaf_ids::<true, NUM_CMP_MIXED, false>,
        };
        // SAFETY: Upfront `assert!`s verify AVX2 and all row/feature/slice bounds.
        unsafe {
            eval_fn(
                arr,
                cont_nodes,
                slot_lids,
                cont_mask,
                nodes,
                data,
                n_cols,
                row_start,
                chunk_leaves,
                num_trees,
                tree_col,
                tile_lids,
                tail_rows,
                tail_nodes,
            );
        }
    }
}

/// Evaluates a sub-tile of `sub_len <= HYBRID_SUB_TILE` rows for a hybrid (`max_depth > 6`)
/// tree into `tile_vals[..sub_len]`:
/// 1. Executes 6 branchless [`FlatArrayTree`] hops across all rows (8x/4x/1x lockstep), storing
///    depth-6 leaf values and branchlessly compacting continuing `(local_row, node_idx)` pairs.
/// 2. Finishes only the compacted minority tail in 8x/4x/1x lockstep pointer traversal.
///
/// # Safety
/// Caller must guarantee `sub_len <= HYBRID_SUB_TILE`, `sub_row_base + sub_len <= matrix.n_rows()`,
/// `nodes` comes from a validated fast-numerical [`FlatTree`] with
/// `tree.n_features() <= matrix.feature_cols()`, and `(arr, cont_nodes, cont_mask)` were
/// populated from `nodes` via [`ArrayTreeScratch::load_from_flat_tree_hybrid`].
#[allow(unsafe_code, clippy::too_many_arguments)]
#[inline(always)]
unsafe fn eval_hybrid_tree_subtile<const MODE: u8, const TAIL_CMP: u8, M: MatrixRows>(
    arr: &FlatArrayTree,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    nodes: &[TreeNode],
    matrix: &M,
    sub_row_base: usize,
    sub_len: usize,
    tile_vals: &mut [f64; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    debug_assert!(sub_len <= HYBRID_SUB_TILE);
    const MASK: usize = HYBRID_SUB_TILE - 1;
    let mut tail_count = 0usize;

    let mut lr = 0usize;
    while lr + 8 <= sub_len {
        // SAFETY: Caller guarantees `sub_row_base + lr + 8 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows8(sub_row_base + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slots = unsafe { eval_array_tree_6_slots_8::<MODE, _>(arr, rows) };
        let out_slice = &mut tile_vals[lr..lr + 8];
        for lane in 0..8 {
            let slot = slots[lane];
            out_slice[lane] = arr.leaves[slot];
            let is_cont = ((cont_mask >> slot) & 1) as usize;
            tail_rows[tail_count & MASK] = (lr + lane) as u16;
            tail_nodes[tail_count & MASK] = cont_nodes[slot];
            tail_count += is_cont;
        }
        lr += 8;
    }
    if lr + 4 <= sub_len {
        // SAFETY: Caller guarantees `sub_row_base + lr + 4 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows4(sub_row_base + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slots = unsafe { eval_array_tree_6_slots_4::<MODE, _>(arr, rows) };
        let out_slice = &mut tile_vals[lr..lr + 4];
        for lane in 0..4 {
            let slot = slots[lane];
            out_slice[lane] = arr.leaves[slot];
            let is_cont = ((cont_mask >> slot) & 1) as usize;
            tail_rows[tail_count & MASK] = (lr + lane) as u16;
            tail_nodes[tail_count & MASK] = cont_nodes[slot];
            tail_count += is_cont;
        }
        lr += 4;
    }
    while lr < sub_len {
        // SAFETY: Caller guarantees `sub_row_base + lr < matrix.n_rows()`.
        let row = unsafe { matrix.fast_row(sub_row_base + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slot = unsafe { eval_array_tree_6_slot_1::<MODE, _>(arr, row) };
        tile_vals[lr] = arr.leaves[slot];
        let is_cont = ((cont_mask >> slot) & 1) as usize;
        tail_rows[tail_count & MASK] = lr as u16;
        tail_nodes[tail_count & MASK] = cont_nodes[slot];
        tail_count += is_cont;
        lr += 1;
    }

    let mut ti = 0usize;
    while ti + 8 <= tail_count {
        let local_rows: [usize; 8] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
        let node_ids: [usize; 8] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
        let rows: [M::FastRow<'_>; 8] = core::array::from_fn(|k| {
            // SAFETY: Every compacted `local_rows[k] < sub_len`, so `sub_row_base + local_rows[k] < n_rows`.
            unsafe { matrix.fast_row(sub_row_base + local_rows[k]) }
        });
        // SAFETY: Every compacted `node_ids[k]` came from a set bit of `cont_mask`, which is a
        // validated internal node index `< nodes.len()`, and feature bounds hold.
        let vals =
            unsafe { finish_numerical_8_from_internal::<TAIL_CMP, _>(nodes, node_ids, rows) };
        for k in 0..8 {
            tile_vals[local_rows[k] & MASK] = vals[k];
        }
        ti += 8;
    }
    if ti + 4 <= tail_count {
        let local_rows: [usize; 4] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
        let node_ids: [usize; 4] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
        let rows: [M::FastRow<'_>; 4] = core::array::from_fn(|k| {
            // SAFETY: Every compacted `local_rows[k] < sub_len`, so `sub_row_base + local_rows[k] < n_rows`.
            unsafe { matrix.fast_row(sub_row_base + local_rows[k]) }
        });
        // SAFETY: Every compacted `node_ids[k]` is a validated internal node index `< nodes.len()`.
        let vals =
            unsafe { finish_numerical_4_from_internal::<TAIL_CMP, _>(nodes, node_ids, rows) };
        for k in 0..4 {
            tile_vals[local_rows[k] & MASK] = vals[k];
        }
        ti += 4;
    }
    while ti < tail_count {
        let r = tail_rows[ti] as usize;
        // SAFETY: `r < sub_len`, so `sub_row_base + r < matrix.n_rows()`.
        let row = unsafe { matrix.fast_row(sub_row_base + r) };
        // SAFETY: `tail_nodes[ti]` is a validated internal node index `< nodes.len()`.
        tile_vals[r & MASK] = unsafe {
            finish_numerical_from_internal::<TAIL_CMP, _>(nodes, tail_nodes[ti] as usize, row)
        };
        ti += 1;
    }
}

#[inline(always)]
const fn any_cont_usize8(cont_mask: u64, slots: &[usize; 8]) -> bool {
    (((cont_mask >> slots[0])
        | (cont_mask >> slots[1])
        | (cont_mask >> slots[2])
        | (cont_mask >> slots[3])
        | (cont_mask >> slots[4])
        | (cont_mask >> slots[5])
        | (cont_mask >> slots[6])
        | (cont_mask >> slots[7]))
        & 1)
        != 0
}

struct HybridSparseBuffers<'a> {
    tile_vals: &'a mut [f64; HYBRID_SUB_TILE],
    tail_rows: &'a mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &'a mut [u32; HYBRID_SUB_TILE],
}

/// Evaluates one dense-tail hybrid (`max_depth > 6`, all 64 depth-6 slots are internal nodes)
/// across a scalar (`num_outputs == 1`) output tile.
///
/// # Safety
/// Caller must guarantee `row_start + tile_out.len() <= matrix.n_rows()`,
/// `tree.n_features() <= matrix.feature_cols()`, and every `cont_nodes[0..64]` is a valid
/// internal node index `< nodes.len()`.
#[allow(unsafe_code)]
#[inline(never)]
unsafe fn eval_hybrid_dense_tree_tile_scalar<const MODE: u8, const TAIL_CMP: u8, M: MatrixRows>(
    arr: &FlatArrayTree,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    nodes: &[TreeNode],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
) {
    let tile_rows = tile_out.len();
    let mut lr = 0usize;
    while lr + 8 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 8 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows8(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slots = unsafe { eval_array_tree_6_slots_8::<MODE, _>(arr, rows) };
        let node_ids: [usize; 8] = core::array::from_fn(|k| cont_nodes[slots[k]] as usize);
        // SAFETY: Caller guarantees every `cont_nodes[0..64]` is a valid internal node index.
        let vals =
            unsafe { finish_numerical_8_from_internal::<TAIL_CMP, _>(nodes, node_ids, rows) };
        for (dst, val) in tile_out[lr..lr + 8].iter_mut().zip(vals) {
            *dst += val;
        }
        lr += 8;
    }
    if lr + 4 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 4 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows4(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slots = unsafe { eval_array_tree_6_slots_4::<MODE, _>(arr, rows) };
        let node_ids: [usize; 4] = core::array::from_fn(|k| cont_nodes[slots[k]] as usize);
        // SAFETY: Caller guarantees every `cont_nodes[0..64]` is a valid internal node index.
        let vals =
            unsafe { finish_numerical_4_from_internal::<TAIL_CMP, _>(nodes, node_ids, rows) };
        for (dst, val) in tile_out[lr..lr + 4].iter_mut().zip(vals) {
            *dst += val;
        }
        lr += 4;
    }
    while lr < tile_rows {
        // SAFETY: Caller guarantees `row_start + lr < matrix.n_rows()`.
        let row = unsafe { matrix.fast_row(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slot = unsafe { eval_array_tree_6_slot_1::<MODE, _>(arr, row) };
        // SAFETY: Caller guarantees every `cont_nodes[0..64]` is a valid internal node index.
        tile_out[lr] += unsafe {
            finish_numerical_from_internal::<TAIL_CMP, _>(nodes, cont_nodes[slot] as usize, row)
        };
        lr += 1;
    }
}

/// Evaluates one high-density-frontier hybrid (`max_depth > 6`, `>= 48` of `64` depth-6 slots
/// continue) across a scalar (`num_outputs == 1`) output tile without compaction buffer traffic.
///
/// # Safety
/// Caller must guarantee `row_start + tile_out.len() <= matrix.n_rows()`,
/// `tree.n_features() <= matrix.feature_cols()`, and `(arr, cont_nodes, cont_mask)` were
/// populated from validated `nodes`.
#[allow(unsafe_code)]
#[inline(never)]
unsafe fn eval_hybrid_mostly_dense_tree_tile_scalar<
    const MODE: u8,
    const TAIL_CMP: u8,
    M: MatrixRows,
>(
    arr: &FlatArrayTree,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    nodes: &[TreeNode],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
) {
    let tile_rows = tile_out.len();
    let mut lr = 0usize;
    while lr + 8 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 8 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows8(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slots = unsafe { eval_array_tree_6_slots_8::<MODE, _>(arr, rows) };
        if !any_cont_usize8(cont_mask, &slots) {
            for (dst, &slot) in tile_out[lr..lr + 8].iter_mut().zip(&slots) {
                *dst += arr.leaves[slot];
            }
        } else {
            let node_ids: [usize; 8] = core::array::from_fn(|k| cont_nodes[slots[k]] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated leaf or internal node `< nodes.len()`.
            let vals = unsafe { finish_numerical_8_from_idx::<TAIL_CMP, _>(nodes, node_ids, rows) };
            for (dst, val) in tile_out[lr..lr + 8].iter_mut().zip(vals) {
                *dst += val;
            }
        }
        lr += 8;
    }
    if lr + 4 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 4 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows4(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slots = unsafe { eval_array_tree_6_slots_4::<MODE, _>(arr, rows) };
        let node_ids: [usize; 4] = core::array::from_fn(|k| cont_nodes[slots[k]] as usize);
        // SAFETY: Every `cont_nodes[0..64]` is a validated leaf or internal node `< nodes.len()`.
        let vals = unsafe { finish_numerical_4_from_idx::<TAIL_CMP, _>(nodes, node_ids, rows) };
        for (dst, val) in tile_out[lr..lr + 4].iter_mut().zip(vals) {
            *dst += val;
        }
        lr += 4;
    }
    while lr < tile_rows {
        // SAFETY: Caller guarantees `row_start + lr < matrix.n_rows()`.
        let row = unsafe { matrix.fast_row(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slot = unsafe { eval_array_tree_6_slot_1::<MODE, _>(arr, row) };
        let val = if ((cont_mask >> slot) & 1) == 0 {
            arr.leaves[slot]
        } else {
            // SAFETY: Set bit of `cont_mask` guarantees `cont_nodes[slot]` is internal `< nodes.len()`.
            unsafe {
                finish_numerical_from_internal::<TAIL_CMP, _>(nodes, cont_nodes[slot] as usize, row)
            }
        };
        tile_out[lr] += val;
        lr += 1;
    }
}

/// Evaluates one sparse-tail hybrid (`max_depth > 6`, mixed depth-6 leaves & continuations)
/// across a scalar (`num_outputs == 1`) output tile.
///
/// # Safety
/// Caller must guarantee `row_start + tile_out.len() <= matrix.n_rows()`,
/// `tree.n_features() <= matrix.feature_cols()`, and `(arr, cont_nodes, cont_mask)` were
/// populated from `nodes` via [`FlatArrayTree::load_from_flat_tree_hybrid`].
#[allow(unsafe_code, clippy::too_many_arguments)]
#[inline(never)]
unsafe fn eval_hybrid_sparse_tree_tile_scalar<const MODE: u8, const TAIL_CMP: u8, M: MatrixRows>(
    arr: &FlatArrayTree,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    nodes: &[TreeNode],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    bufs: &mut HybridSparseBuffers<'_>,
) {
    let tile_rows = tile_out.len();

    let mut sub_off = 0usize;
    while sub_off < tile_rows {
        let sub_len = (tile_rows - sub_off).min(HYBRID_SUB_TILE);
        // SAFETY: `row_start + sub_off + sub_len <= row_start + tile_rows <= matrix.n_rows()`
        // and caller guarantees validated tree/feature bounds.
        unsafe {
            eval_hybrid_tree_subtile::<MODE, TAIL_CMP, M>(
                arr,
                cont_nodes,
                cont_mask,
                nodes,
                matrix,
                row_start + sub_off,
                sub_len,
                bufs.tile_vals,
                bufs.tail_rows,
                bufs.tail_nodes,
            );
        }
        for (dst, &val) in tile_out[sub_off..sub_off + sub_len]
            .iter_mut()
            .zip(&bufs.tile_vals[..sub_len])
        {
            *dst += val;
        }
        sub_off += sub_len;
    }
}

/// Evaluates one fast-numerical [`FlatTree`] via pointer chasing across a scalar
/// (`num_outputs == 1`) output tile using 8-row, 4-row, and 1-row unrolling, specialized on
/// `NO_NAN`.
///
/// # Safety
/// Caller must guarantee `row_start + tile_out.len() <= matrix.n_rows()`, `nodes` comes from
/// a validated fast-numerical [`FlatTree`] with `tree.n_features() <= matrix.feature_cols()`,
/// and whenever `NO_NAN == true`, none of the values read from `matrix` are `NaN`.
#[allow(unsafe_code)]
#[inline(never)]
unsafe fn eval_pointer_tree_tile_scalar_mode<const CMP: u8, const NO_NAN: bool, M: MatrixRows>(
    nodes: &[TreeNode],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
) {
    let tile_rows = tile_out.len();
    let mut lr = 0usize;
    while lr + 8 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 8 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows8(row_start + lr) };
        // SAFETY: Caller guarantees validated `nodes`, feature bounds, and `NO_NAN` invariant.
        let vals = unsafe { eval_tree_numerical_8_mode::<CMP, NO_NAN, _>(nodes, rows) };
        for (dst, val) in tile_out[lr..lr + 8].iter_mut().zip(vals) {
            *dst += val;
        }
        lr += 8;
    }
    if lr + 4 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 4 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows4(row_start + lr) };
        // SAFETY: Caller guarantees validated `nodes` and feature bounds.
        let vals = unsafe { eval_tree_numerical_4::<CMP, _>(nodes, rows) };
        for (dst, val) in tile_out[lr..lr + 4].iter_mut().zip(vals) {
            *dst += val;
        }
        lr += 4;
    }
    while lr < tile_rows {
        // SAFETY: Caller guarantees `row_start + lr < matrix.n_rows()`.
        let row = unsafe { matrix.fast_row(row_start + lr) };
        // SAFETY: Caller guarantees validated `nodes` (`nodes.len() >= 1`) and feature bounds.
        tile_out[lr] += unsafe { finish_numerical_val_from_idx_unchecked::<CMP, _>(nodes, 0, row) };
        lr += 1;
    }
}

/// Dispatches pointer-chasing evaluation for one validated fast-numerical [`FlatTree`] across a
/// scalar tile, specializing on comparison mode and `NO_NAN`.
///
/// # Safety
/// Caller must guarantee `row_start + tile_out.len() <= matrix.n_rows()`,
/// `tree.n_features() <= matrix.feature_cols()`, and `NO_NAN` accuracy.
#[allow(unsafe_code)]
#[inline(always)]
pub(super) unsafe fn eval_pointer_tree_tile_scalar_auto_mode<const NO_NAN: bool, M: MatrixRows>(
    tree: &FlatTree,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
) {
    let nodes = tree.nodes();
    match tree_num_cmp_mode(tree) {
        NUM_CMP_LE => {
            // SAFETY: Caller guarantees bounds, fast-numerical tree, and `NO_NAN` invariant.
            unsafe {
                eval_pointer_tree_tile_scalar_mode::<NUM_CMP_LE, NO_NAN, M>(
                    nodes, matrix, row_start, tile_out,
                )
            };
        }
        NUM_CMP_LT => {
            // SAFETY: Caller guarantees bounds, fast-numerical tree, and `NO_NAN` invariant.
            unsafe {
                eval_pointer_tree_tile_scalar_mode::<NUM_CMP_LT, NO_NAN, M>(
                    nodes, matrix, row_start, tile_out,
                )
            };
        }
        _ => {
            // SAFETY: Caller guarantees bounds, fast-numerical tree, and `NO_NAN` invariant.
            unsafe {
                eval_pointer_tree_tile_scalar_mode::<NUM_CMP_MIXED, NO_NAN, M>(
                    nodes, matrix, row_start, tile_out,
                )
            };
        }
    }
}

/// Dispatches pointer-chasing evaluation for one validated fast-numerical [`FlatTree`] across a
/// scalar tile, specializing on uniform `<=`, uniform `<`, or mixed `<`/`<=`.
///
/// # Safety
/// Caller must guarantee `row_start + tile_out.len() <= matrix.n_rows()` and
/// `tree.n_features() <= matrix.feature_cols()`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn eval_pointer_tree_tile_scalar_auto<M: MatrixRows>(
    tree: &FlatTree,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
) {
    // SAFETY: Caller guarantees row/feature bounds and `tree` is validated fast-numerical.
    unsafe {
        eval_pointer_tree_tile_scalar_auto_mode::<false, M>(tree, matrix, row_start, tile_out)
    };
}

type HybridDenseScalarFn<M> =
    unsafe fn(&FlatArrayTree, &[u32; ARRAY_TREE_MAX_LEAVES], &[TreeNode], &M, usize, &mut [f64]);
type HybridMostlyDenseScalarFn<M> = unsafe fn(
    &FlatArrayTree,
    &[u32; ARRAY_TREE_MAX_LEAVES],
    u64,
    &[TreeNode],
    &M,
    usize,
    &mut [f64],
);
type HybridSparseScalarFn<M> = unsafe fn(
    &FlatArrayTree,
    &[u32; ARRAY_TREE_MAX_LEAVES],
    u64,
    &[TreeNode],
    &M,
    usize,
    &mut [f64],
    &mut HybridSparseBuffers<'_>,
);
type HybridDenseMultiFn<M> = unsafe fn(
    &FlatArrayTree,
    &[u32; ARRAY_TREE_MAX_LEAVES],
    &[TreeNode],
    &M,
    usize,
    &mut [f64],
    usize,
    usize,
);
type HybridMostlyDenseMultiFn<M> = unsafe fn(
    &FlatArrayTree,
    &[u32; ARRAY_TREE_MAX_LEAVES],
    u64,
    &[TreeNode],
    &M,
    usize,
    &mut [f64],
    usize,
    usize,
);
type HybridSparseMultiFn<M> = unsafe fn(
    &FlatArrayTree,
    &[u32; ARRAY_TREE_MAX_LEAVES],
    u64,
    &[TreeNode],
    &M,
    usize,
    &mut [f64],
    usize,
    usize,
    &mut HybridSparseBuffers<'_>,
);

/// Evaluates an already-loaded [`FlatArrayTree`] (`depth_tag in 1..=6` or hybrid `depth_tag > 6`)
/// across a validated scalar (`num_outputs == 1`) tile.
///
/// # Safety
/// Caller must guarantee `row_start + tile_out.len() <= matrix.n_rows()`, all split/continuation
/// features `< matrix.feature_cols()`, and `(arr, cont_nodes, cont_mask)` were populated from
/// validated `nodes`.
#[allow(unsafe_code, clippy::too_many_arguments)]
#[inline]
unsafe fn eval_loaded_general_tree_scalar<M: MatrixRows>(
    arr: &FlatArrayTree,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    depth_tag: u8,
    mode: u8,
    cont_mask: u64,
    nodes: &[TreeNode],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    bufs: &mut HybridSparseBuffers<'_>,
) {
    if (depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
        let eval_fn: unsafe fn(&FlatArrayTree, &M, usize, &mut [f64]) = match (depth_tag, mode) {
            (1, ARRAY_MODE_LE_DEF_LEFT) => {
                eval_array_tree_tile_scalar_const::<1, ARRAY_MODE_LE_DEF_LEFT, M>
            }
            (1, ARRAY_MODE_LE_MIXED_DEF) => {
                eval_array_tree_tile_scalar_const::<1, ARRAY_MODE_LE_MIXED_DEF, M>
            }
            (1, ARRAY_MODE_LT_DEF_LEFT) => {
                eval_array_tree_tile_scalar_const::<1, ARRAY_MODE_LT_DEF_LEFT, M>
            }
            (1, ARRAY_MODE_LT_MIXED_DEF) => {
                eval_array_tree_tile_scalar_const::<1, ARRAY_MODE_LT_MIXED_DEF, M>
            }
            (1, _) => eval_array_tree_tile_scalar_const::<1, ARRAY_MODE_MIXED, M>,
            (2, ARRAY_MODE_LE_DEF_LEFT) => {
                eval_array_tree_tile_scalar_const::<2, ARRAY_MODE_LE_DEF_LEFT, M>
            }
            (2, ARRAY_MODE_LE_MIXED_DEF) => {
                eval_array_tree_tile_scalar_const::<2, ARRAY_MODE_LE_MIXED_DEF, M>
            }
            (2, ARRAY_MODE_LT_DEF_LEFT) => {
                eval_array_tree_tile_scalar_const::<2, ARRAY_MODE_LT_DEF_LEFT, M>
            }
            (2, ARRAY_MODE_LT_MIXED_DEF) => {
                eval_array_tree_tile_scalar_const::<2, ARRAY_MODE_LT_MIXED_DEF, M>
            }
            (2, _) => eval_array_tree_tile_scalar_const::<2, ARRAY_MODE_MIXED, M>,
            (3, ARRAY_MODE_LE_DEF_LEFT) => {
                eval_array_tree_tile_scalar_const::<3, ARRAY_MODE_LE_DEF_LEFT, M>
            }
            (3, ARRAY_MODE_LE_MIXED_DEF) => {
                eval_array_tree_tile_scalar_const::<3, ARRAY_MODE_LE_MIXED_DEF, M>
            }
            (3, ARRAY_MODE_LT_DEF_LEFT) => {
                eval_array_tree_tile_scalar_const::<3, ARRAY_MODE_LT_DEF_LEFT, M>
            }
            (3, ARRAY_MODE_LT_MIXED_DEF) => {
                eval_array_tree_tile_scalar_const::<3, ARRAY_MODE_LT_MIXED_DEF, M>
            }
            (3, _) => eval_array_tree_tile_scalar_const::<3, ARRAY_MODE_MIXED, M>,
            (4, ARRAY_MODE_LE_DEF_LEFT) => {
                eval_array_tree_tile_scalar_const::<4, ARRAY_MODE_LE_DEF_LEFT, M>
            }
            (4, ARRAY_MODE_LE_MIXED_DEF) => {
                eval_array_tree_tile_scalar_const::<4, ARRAY_MODE_LE_MIXED_DEF, M>
            }
            (4, ARRAY_MODE_LT_DEF_LEFT) => {
                eval_array_tree_tile_scalar_const::<4, ARRAY_MODE_LT_DEF_LEFT, M>
            }
            (4, ARRAY_MODE_LT_MIXED_DEF) => {
                eval_array_tree_tile_scalar_const::<4, ARRAY_MODE_LT_MIXED_DEF, M>
            }
            (4, _) => eval_array_tree_tile_scalar_const::<4, ARRAY_MODE_MIXED, M>,
            (5, ARRAY_MODE_LE_DEF_LEFT) => {
                eval_array_tree_tile_scalar_const::<5, ARRAY_MODE_LE_DEF_LEFT, M>
            }
            (5, ARRAY_MODE_LE_MIXED_DEF) => {
                eval_array_tree_tile_scalar_const::<5, ARRAY_MODE_LE_MIXED_DEF, M>
            }
            (5, ARRAY_MODE_LT_DEF_LEFT) => {
                eval_array_tree_tile_scalar_const::<5, ARRAY_MODE_LT_DEF_LEFT, M>
            }
            (5, ARRAY_MODE_LT_MIXED_DEF) => {
                eval_array_tree_tile_scalar_const::<5, ARRAY_MODE_LT_MIXED_DEF, M>
            }
            (5, _) => eval_array_tree_tile_scalar_const::<5, ARRAY_MODE_MIXED, M>,
            (_, ARRAY_MODE_LE_DEF_LEFT) => {
                eval_array_tree_tile_scalar_const::<6, ARRAY_MODE_LE_DEF_LEFT, M>
            }
            (_, ARRAY_MODE_LE_MIXED_DEF) => {
                eval_array_tree_tile_scalar_const::<6, ARRAY_MODE_LE_MIXED_DEF, M>
            }
            (_, ARRAY_MODE_LT_DEF_LEFT) => {
                eval_array_tree_tile_scalar_const::<6, ARRAY_MODE_LT_DEF_LEFT, M>
            }
            (_, ARRAY_MODE_LT_MIXED_DEF) => {
                eval_array_tree_tile_scalar_const::<6, ARRAY_MODE_LT_MIXED_DEF, M>
            }
            (_, _) => eval_array_tree_tile_scalar_const::<6, ARRAY_MODE_MIXED, M>,
        };
        // SAFETY: Caller guarantees row/feature bounds and `arr` was populated from validated `nodes`.
        unsafe { eval_fn(arr, matrix, row_start, tile_out) };
    } else if cont_mask == u64::MAX {
        let eval_fn: HybridDenseScalarFn<M> = match mode {
            ARRAY_MODE_LE_DEF_LEFT => {
                eval_hybrid_dense_tree_tile_scalar::<ARRAY_MODE_LE_DEF_LEFT, NUM_CMP_LE, M>
            }
            ARRAY_MODE_LE_MIXED_DEF => {
                eval_hybrid_dense_tree_tile_scalar::<ARRAY_MODE_LE_MIXED_DEF, NUM_CMP_LE, M>
            }
            ARRAY_MODE_LT_DEF_LEFT => {
                eval_hybrid_dense_tree_tile_scalar::<ARRAY_MODE_LT_DEF_LEFT, NUM_CMP_LT, M>
            }
            ARRAY_MODE_LT_MIXED_DEF => {
                eval_hybrid_dense_tree_tile_scalar::<ARRAY_MODE_LT_MIXED_DEF, NUM_CMP_LT, M>
            }
            _ => eval_hybrid_dense_tree_tile_scalar::<ARRAY_MODE_MIXED, NUM_CMP_MIXED, M>,
        };
        // SAFETY: Caller guarantees row/feature bounds and `cont_mask == u64::MAX` guarantees all
        // 64 entries of `cont_nodes` are valid internal node indices.
        unsafe { eval_fn(arr, cont_nodes, nodes, matrix, row_start, tile_out) };
    } else if cont_mask.count_ones() >= HYBRID_DENSE_FRONTIER_MIN_SLOTS {
        let eval_fn: HybridMostlyDenseScalarFn<M> = match mode {
            ARRAY_MODE_LE_DEF_LEFT => {
                eval_hybrid_mostly_dense_tree_tile_scalar::<ARRAY_MODE_LE_DEF_LEFT, NUM_CMP_LE, M>
            }
            ARRAY_MODE_LE_MIXED_DEF => {
                eval_hybrid_mostly_dense_tree_tile_scalar::<ARRAY_MODE_LE_MIXED_DEF, NUM_CMP_LE, M>
            }
            ARRAY_MODE_LT_DEF_LEFT => {
                eval_hybrid_mostly_dense_tree_tile_scalar::<ARRAY_MODE_LT_DEF_LEFT, NUM_CMP_LT, M>
            }
            ARRAY_MODE_LT_MIXED_DEF => {
                eval_hybrid_mostly_dense_tree_tile_scalar::<ARRAY_MODE_LT_MIXED_DEF, NUM_CMP_LT, M>
            }
            _ => eval_hybrid_mostly_dense_tree_tile_scalar::<ARRAY_MODE_MIXED, NUM_CMP_MIXED, M>,
        };
        // SAFETY: Caller guarantees row/feature bounds and `(arr, cont_nodes, cont_mask)` were
        // populated from validated `nodes`.
        unsafe {
            eval_fn(
                arr, cont_nodes, cont_mask, nodes, matrix, row_start, tile_out,
            );
        }
    } else {
        let eval_fn: HybridSparseScalarFn<M> = match mode {
            ARRAY_MODE_LE_DEF_LEFT => {
                eval_hybrid_sparse_tree_tile_scalar::<ARRAY_MODE_LE_DEF_LEFT, NUM_CMP_LE, M>
            }
            ARRAY_MODE_LE_MIXED_DEF => {
                eval_hybrid_sparse_tree_tile_scalar::<ARRAY_MODE_LE_MIXED_DEF, NUM_CMP_LE, M>
            }
            ARRAY_MODE_LT_DEF_LEFT => {
                eval_hybrid_sparse_tree_tile_scalar::<ARRAY_MODE_LT_DEF_LEFT, NUM_CMP_LT, M>
            }
            ARRAY_MODE_LT_MIXED_DEF => {
                eval_hybrid_sparse_tree_tile_scalar::<ARRAY_MODE_LT_MIXED_DEF, NUM_CMP_LT, M>
            }
            _ => eval_hybrid_sparse_tree_tile_scalar::<ARRAY_MODE_MIXED, NUM_CMP_MIXED, M>,
        };
        // SAFETY: Caller guarantees row/feature bounds and `(arr, cont_nodes, cont_mask)` were
        // populated from validated `nodes`.
        unsafe {
            eval_fn(
                arr, cont_nodes, cont_mask, nodes, matrix, row_start, tile_out, bufs,
            );
        }
    }
}

/// Dispatches one validated fast-numerical [`FlatTree`] (`<=`, `<`, or mixed) across a scalar
/// (`num_outputs == 1`) tile: 0-depth stump vector add, AVX2 [`FlatArrayTreeF32`] / Hybrid Top-6
/// (`f32`), L1d-resident [`FlatArrayTree`] (`1 <= max_depth <= 6`), Hybrid Top-6 + Tail
/// (`max_depth > 6`), or 8-row interleaved pointer chasing on small tiles.
#[allow(unsafe_code)]
#[inline]
fn eval_numerical_tree_tile_scalar<M: MatrixRows>(
    tree: &FlatTree,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    scratch: &mut ArrayTreeScratch,
    simd_mode: PredictSimdMode,
) {
    let tile_rows = tile_out.len();
    if tile_rows == 0 {
        return;
    }
    let nodes = tree.nodes();
    let max_depth = tree.max_depth();

    if max_depth == 0 {
        let leaf_val = nodes[0].threshold_or_value;
        for acc in tile_out.iter_mut() {
            *acc += leaf_val;
        }
        return;
    }

    assert!(
        row_start
            .checked_add(tile_rows)
            .is_some_and(|end| end <= matrix.n_rows())
            && tree.n_features() <= matrix.feature_cols(),
        "validated numerical tile bounds violated"
    );

    let simd_lanes = simd_mode.simd_f32_lanes(matrix);
    if tile_rows >= flat_tree_min_simd_tile_rows(max_depth, tree.num_leaves(), simd_lanes) {
        let cmp_mode = tree_num_cmp_mode(tree);
        #[cfg(target_arch = "x86_64")]
        if let Some((data, n_cols)) = matrix.row_major_f32() {
            if simd_mode.has_avx512() && n_cols <= predict_avx512::AVX512_MAX_GATHER_COLS {
                if max_depth <= ARRAY_TREE_MAX_DEPTH as u32 {
                    predict_avx512::dispatch_scalar(
                        scratch,
                        nodes,
                        max_depth as usize,
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                    );
                } else {
                    predict_avx512::dispatch_hybrid_scalar(
                        scratch,
                        tree.n_features(),
                        nodes,
                        cmp_mode,
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                    );
                }
                return;
            }
            if simd_mode.has_avx2() && n_cols <= (i32::MAX as usize) / 8 {
                if max_depth <= ARRAY_TREE_MAX_DEPTH as u32 {
                    avx2_array_f32::dispatch_scalar(
                        scratch,
                        nodes,
                        max_depth as usize,
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                    );
                } else {
                    avx2_array_f32::dispatch_hybrid_scalar(
                        scratch, nodes, cmp_mode, data, n_cols, row_start, tile_out,
                    );
                }
                return;
            }
        }

        let (depth_tag, cont_mask, any_default_right) = if max_depth <= ARRAY_TREE_MAX_DEPTH as u32
        {
            let any_dr = scratch.load_from_flat_tree(nodes, max_depth as usize);
            (max_depth as u8, 0, any_dr)
        } else {
            let (cm, any_dr) = scratch.load_from_flat_tree_hybrid(nodes);
            ((ARRAY_TREE_MAX_DEPTH + 1) as u8, cm, any_dr)
        };
        let mode = select_array_mode(cmp_mode, any_default_right);
        let cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES] = scratch.src_nodes
            [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES]
            .try_into()
            .expect("depth-6 continuation slice has exact length ARRAY_TREE_MAX_LEAVES");
        let mut bufs = HybridSparseBuffers {
            tile_vals: &mut scratch.tile_vals,
            tail_rows: &mut scratch.tail_rows,
            tail_nodes: &mut scratch.tail_nodes,
        };
        // SAFETY: Upfront `assert!` proves row/feature bounds and `scratch` was populated from
        // validated `nodes`.
        unsafe {
            eval_loaded_general_tree_scalar(
                &scratch.tree,
                cont_nodes,
                depth_tag,
                mode,
                cont_mask,
                nodes,
                matrix,
                row_start,
                tile_out,
                &mut bufs,
            );
        }
        return;
    }

    // SAFETY: Upfront `assert!` proves row/feature bounds and `tree` is validated fast-numerical.
    unsafe { eval_pointer_tree_tile_scalar_auto(tree, matrix, row_start, tile_out) };
}

/// Evaluates one compile-time depth `D` [`FlatArrayTree`] into output channel `out_idx` of a
/// multi-output tile (`num_outputs > 1`) using explicitly unrolled 8-row, 4-row, and 1-row
/// traversal.
///
/// # Safety
/// Caller must guarantee `row_start + tile_out.len() / num_outputs <= matrix.n_rows()` and every
/// materialized slot feature in `arr.internal[1..(1<<D)]` is `< matrix.feature_cols()`.
#[allow(unsafe_code)]
#[inline(never)]
unsafe fn eval_array_tree_tile_multi_const<const D: usize, const MODE: u8, M: MatrixRows>(
    arr: &FlatArrayTree,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
) {
    let tile_rows = tile_out.len() / num_outputs;
    let mut lr = 0usize;
    while lr + 8 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 8 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows8(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let vals = unsafe { eval_array_tree_8_const::<D, MODE, _>(arr, rows) };
        for (row_out, val) in tile_out[lr * num_outputs..(lr + 8) * num_outputs]
            .chunks_exact_mut(num_outputs)
            .zip(vals)
        {
            row_out[out_idx] += val;
        }
        lr += 8;
    }
    if lr + 4 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 4 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows4(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let vals = unsafe { eval_array_tree_4_const::<D, MODE, _>(arr, rows) };
        for (row_out, val) in tile_out[lr * num_outputs..(lr + 4) * num_outputs]
            .chunks_exact_mut(num_outputs)
            .zip(vals)
        {
            row_out[out_idx] += val;
        }
        lr += 4;
    }
    while lr < tile_rows {
        // SAFETY: Caller guarantees `row_start + lr < matrix.n_rows()`.
        let row = unsafe { matrix.fast_row(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        tile_out[lr * num_outputs + out_idx] +=
            unsafe { eval_array_tree_1_const::<D, MODE, _>(arr, row) };
        lr += 1;
    }
}

/// Evaluates one dense-tail hybrid (`max_depth > 6`, all 64 depth-6 slots are internal nodes)
/// into output channel `out_idx` of a multi-output tile (`num_outputs > 1`).
///
/// # Safety
/// Caller must guarantee `row_start + tile_out.len() / num_outputs <= matrix.n_rows()`,
/// `tree.n_features() <= matrix.feature_cols()`, and every `cont_nodes[0..64]` is a valid
/// internal node index `< nodes.len()`.
#[allow(unsafe_code, clippy::too_many_arguments)]
#[inline(never)]
unsafe fn eval_hybrid_dense_tree_tile_multi<const MODE: u8, const TAIL_CMP: u8, M: MatrixRows>(
    arr: &FlatArrayTree,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    nodes: &[TreeNode],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
) {
    let tile_rows = tile_out.len() / num_outputs;
    let mut lr = 0usize;
    while lr + 8 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 8 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows8(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slots = unsafe { eval_array_tree_6_slots_8::<MODE, _>(arr, rows) };
        let node_ids: [usize; 8] = core::array::from_fn(|k| cont_nodes[slots[k]] as usize);
        // SAFETY: Caller guarantees every `cont_nodes[0..64]` is a valid internal node index.
        let vals =
            unsafe { finish_numerical_8_from_internal::<TAIL_CMP, _>(nodes, node_ids, rows) };
        for (row_out, val) in tile_out[lr * num_outputs..(lr + 8) * num_outputs]
            .chunks_exact_mut(num_outputs)
            .zip(vals)
        {
            row_out[out_idx] += val;
        }
        lr += 8;
    }
    if lr + 4 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 4 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows4(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slots = unsafe { eval_array_tree_6_slots_4::<MODE, _>(arr, rows) };
        let node_ids: [usize; 4] = core::array::from_fn(|k| cont_nodes[slots[k]] as usize);
        // SAFETY: Caller guarantees every `cont_nodes[0..64]` is a valid internal node index.
        let vals =
            unsafe { finish_numerical_4_from_internal::<TAIL_CMP, _>(nodes, node_ids, rows) };
        for (row_out, val) in tile_out[lr * num_outputs..(lr + 4) * num_outputs]
            .chunks_exact_mut(num_outputs)
            .zip(vals)
        {
            row_out[out_idx] += val;
        }
        lr += 4;
    }
    while lr < tile_rows {
        // SAFETY: Caller guarantees `row_start + lr < matrix.n_rows()`.
        let row = unsafe { matrix.fast_row(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slot = unsafe { eval_array_tree_6_slot_1::<MODE, _>(arr, row) };
        // SAFETY: Caller guarantees every `cont_nodes[0..64]` is a valid internal node index.
        tile_out[lr * num_outputs + out_idx] += unsafe {
            finish_numerical_from_internal::<TAIL_CMP, _>(nodes, cont_nodes[slot] as usize, row)
        };
        lr += 1;
    }
}

/// Evaluates one high-density-frontier hybrid (`max_depth > 6`, `>= 48` of `64` depth-6 slots
/// continue) into output channel `out_idx` of a multi-output tile without compaction traffic.
///
/// # Safety
/// Caller must guarantee `row_start + tile_out.len() / num_outputs <= matrix.n_rows()`,
/// `tree.n_features() <= matrix.feature_cols()`, and `(arr, cont_nodes, cont_mask)` were
/// populated from validated `nodes`.
#[allow(unsafe_code, clippy::too_many_arguments)]
#[inline(never)]
unsafe fn eval_hybrid_mostly_dense_tree_tile_multi<
    const MODE: u8,
    const TAIL_CMP: u8,
    M: MatrixRows,
>(
    arr: &FlatArrayTree,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    nodes: &[TreeNode],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
) {
    let tile_rows = tile_out.len() / num_outputs;
    let mut lr = 0usize;
    while lr + 8 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 8 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows8(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slots = unsafe { eval_array_tree_6_slots_8::<MODE, _>(arr, rows) };
        if !any_cont_usize8(cont_mask, &slots) {
            for (row_out, &slot) in tile_out[lr * num_outputs..(lr + 8) * num_outputs]
                .chunks_exact_mut(num_outputs)
                .zip(&slots)
            {
                row_out[out_idx] += arr.leaves[slot];
            }
        } else {
            let node_ids: [usize; 8] = core::array::from_fn(|k| cont_nodes[slots[k]] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated leaf or internal node `< nodes.len()`.
            let vals = unsafe { finish_numerical_8_from_idx::<TAIL_CMP, _>(nodes, node_ids, rows) };
            for (row_out, val) in tile_out[lr * num_outputs..(lr + 8) * num_outputs]
                .chunks_exact_mut(num_outputs)
                .zip(vals)
            {
                row_out[out_idx] += val;
            }
        }
        lr += 8;
    }
    if lr + 4 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 4 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows4(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slots = unsafe { eval_array_tree_6_slots_4::<MODE, _>(arr, rows) };
        let node_ids: [usize; 4] = core::array::from_fn(|k| cont_nodes[slots[k]] as usize);
        // SAFETY: Every `cont_nodes[0..64]` is a validated leaf or internal node `< nodes.len()`.
        let vals = unsafe { finish_numerical_4_from_idx::<TAIL_CMP, _>(nodes, node_ids, rows) };
        for (row_out, val) in tile_out[lr * num_outputs..(lr + 4) * num_outputs]
            .chunks_exact_mut(num_outputs)
            .zip(vals)
        {
            row_out[out_idx] += val;
        }
        lr += 4;
    }
    while lr < tile_rows {
        // SAFETY: Caller guarantees `row_start + lr < matrix.n_rows()`.
        let row = unsafe { matrix.fast_row(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slot = unsafe { eval_array_tree_6_slot_1::<MODE, _>(arr, row) };
        let val = if ((cont_mask >> slot) & 1) == 0 {
            arr.leaves[slot]
        } else {
            // SAFETY: Set bit of `cont_mask` guarantees `cont_nodes[slot]` is internal `< nodes.len()`.
            unsafe {
                finish_numerical_from_internal::<TAIL_CMP, _>(nodes, cont_nodes[slot] as usize, row)
            }
        };
        tile_out[lr * num_outputs + out_idx] += val;
        lr += 1;
    }
}

/// Evaluates one sparse-tail hybrid (`max_depth > 6`, mixed depth-6 leaves & continuations)
/// into output channel `out_idx` of a multi-output tile (`num_outputs > 1`).
///
/// # Safety
/// Caller must guarantee `row_start + tile_out.len() / num_outputs <= matrix.n_rows()`,
/// `tree.n_features() <= matrix.feature_cols()`, and `(arr, cont_nodes, cont_mask)` were
/// populated from `nodes` via [`FlatArrayTree::load_from_flat_tree_hybrid`].
#[allow(unsafe_code, clippy::too_many_arguments)]
#[inline(never)]
unsafe fn eval_hybrid_sparse_tree_tile_multi<const MODE: u8, const TAIL_CMP: u8, M: MatrixRows>(
    arr: &FlatArrayTree,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    nodes: &[TreeNode],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
    bufs: &mut HybridSparseBuffers<'_>,
) {
    let tile_rows = tile_out.len() / num_outputs;

    let mut sub_off = 0usize;
    while sub_off < tile_rows {
        let sub_len = (tile_rows - sub_off).min(HYBRID_SUB_TILE);
        // SAFETY: `row_start + sub_off + sub_len <= row_start + tile_rows <= matrix.n_rows()`
        // and caller guarantees validated tree/feature bounds.
        unsafe {
            eval_hybrid_tree_subtile::<MODE, TAIL_CMP, M>(
                arr,
                cont_nodes,
                cont_mask,
                nodes,
                matrix,
                row_start + sub_off,
                sub_len,
                bufs.tile_vals,
                bufs.tail_rows,
                bufs.tail_nodes,
            );
        }
        for (row_out, &val) in tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs]
            .chunks_exact_mut(num_outputs)
            .zip(&bufs.tile_vals[..sub_len])
        {
            row_out[out_idx] += val;
        }
        sub_off += sub_len;
    }
}

/// Evaluates one fast-numerical [`FlatTree`] via pointer chasing into output channel `out_idx` of
/// a multi-output tile (`num_outputs > 1`) using 8-row, 4-row, and 1-row unrolling.
///
/// # Safety
/// Caller must guarantee `row_start + tile_out.len() / num_outputs <= matrix.n_rows()` and `nodes`
/// comes from a validated fast-numerical [`FlatTree`] with
/// `tree.n_features() <= matrix.feature_cols()`.
#[allow(unsafe_code)]
#[inline(never)]
unsafe fn eval_pointer_tree_tile_multi<const CMP: u8, M: MatrixRows>(
    nodes: &[TreeNode],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
) {
    let tile_rows = tile_out.len() / num_outputs;
    let mut lr = 0usize;
    while lr + 8 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 8 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows8(row_start + lr) };
        // SAFETY: Caller guarantees validated `nodes` and feature bounds.
        let vals = unsafe { eval_tree_numerical_8::<CMP, _>(nodes, rows) };
        for (row_out, val) in tile_out[lr * num_outputs..(lr + 8) * num_outputs]
            .chunks_exact_mut(num_outputs)
            .zip(vals)
        {
            row_out[out_idx] += val;
        }
        lr += 8;
    }
    if lr + 4 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 4 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows4(row_start + lr) };
        // SAFETY: Caller guarantees validated `nodes` and feature bounds.
        let vals = unsafe { eval_tree_numerical_4::<CMP, _>(nodes, rows) };
        for (row_out, val) in tile_out[lr * num_outputs..(lr + 4) * num_outputs]
            .chunks_exact_mut(num_outputs)
            .zip(vals)
        {
            row_out[out_idx] += val;
        }
        lr += 4;
    }
    while lr < tile_rows {
        // SAFETY: Caller guarantees `row_start + lr < matrix.n_rows()`.
        let row = unsafe { matrix.fast_row(row_start + lr) };
        // SAFETY: Caller guarantees validated `nodes` (`nodes.len() >= 1`) and feature bounds.
        tile_out[lr * num_outputs + out_idx] +=
            unsafe { finish_numerical_val_from_idx_unchecked::<CMP, _>(nodes, 0, row) };
        lr += 1;
    }
}

/// Dispatches pointer-chasing evaluation for one validated fast-numerical [`FlatTree`] into output
/// channel `out_idx` of a multi-output tile, specializing on uniform `<=`, uniform `<`, or mixed.
///
/// # Safety
/// Caller must guarantee `row_start + tile_out.len() / num_outputs <= matrix.n_rows()` and
/// `tree.n_features() <= matrix.feature_cols()`.
#[allow(unsafe_code)]
#[inline(always)]
unsafe fn eval_pointer_tree_tile_multi_auto<M: MatrixRows>(
    tree: &FlatTree,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
) {
    let nodes = tree.nodes();
    match tree_num_cmp_mode(tree) {
        NUM_CMP_LE => {
            // SAFETY: Caller guarantees row/feature bounds and `tree` is validated fast-numerical.
            unsafe {
                eval_pointer_tree_tile_multi::<NUM_CMP_LE, M>(
                    nodes,
                    matrix,
                    row_start,
                    tile_out,
                    num_outputs,
                    out_idx,
                );
            }
        }
        NUM_CMP_LT => {
            // SAFETY: Caller guarantees row/feature bounds and `tree` is validated fast-numerical.
            unsafe {
                eval_pointer_tree_tile_multi::<NUM_CMP_LT, M>(
                    nodes,
                    matrix,
                    row_start,
                    tile_out,
                    num_outputs,
                    out_idx,
                );
            }
        }
        _ => {
            // SAFETY: Caller guarantees row/feature bounds and `tree` is validated fast-numerical.
            unsafe {
                eval_pointer_tree_tile_multi::<NUM_CMP_MIXED, M>(
                    nodes,
                    matrix,
                    row_start,
                    tile_out,
                    num_outputs,
                    out_idx,
                );
            }
        }
    }
}

/// Evaluates an already-loaded [`FlatArrayTree`] (`depth_tag in 1..=6` or hybrid `depth_tag > 6`)
/// into output channel `out_idx` of a validated multi-output (`num_outputs > 1`) tile.
///
/// # Safety
/// Caller must guarantee `row_start + tile_out.len() / num_outputs <= matrix.n_rows()`,
/// `out_idx < num_outputs`, all split/continuation features `< matrix.feature_cols()`, and
/// `(arr, cont_nodes, cont_mask)` were populated from validated `nodes`.
#[allow(unsafe_code, clippy::too_many_arguments)]
#[inline]
unsafe fn eval_loaded_general_tree_multi<M: MatrixRows>(
    arr: &FlatArrayTree,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    depth_tag: u8,
    mode: u8,
    cont_mask: u64,
    nodes: &[TreeNode],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
    bufs: &mut HybridSparseBuffers<'_>,
) {
    if (depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
        let eval_fn: unsafe fn(&FlatArrayTree, &M, usize, &mut [f64], usize, usize) =
            match (depth_tag, mode) {
                (1, ARRAY_MODE_LE_DEF_LEFT) => {
                    eval_array_tree_tile_multi_const::<1, ARRAY_MODE_LE_DEF_LEFT, M>
                }
                (1, ARRAY_MODE_LE_MIXED_DEF) => {
                    eval_array_tree_tile_multi_const::<1, ARRAY_MODE_LE_MIXED_DEF, M>
                }
                (1, ARRAY_MODE_LT_DEF_LEFT) => {
                    eval_array_tree_tile_multi_const::<1, ARRAY_MODE_LT_DEF_LEFT, M>
                }
                (1, ARRAY_MODE_LT_MIXED_DEF) => {
                    eval_array_tree_tile_multi_const::<1, ARRAY_MODE_LT_MIXED_DEF, M>
                }
                (1, _) => eval_array_tree_tile_multi_const::<1, ARRAY_MODE_MIXED, M>,
                (2, ARRAY_MODE_LE_DEF_LEFT) => {
                    eval_array_tree_tile_multi_const::<2, ARRAY_MODE_LE_DEF_LEFT, M>
                }
                (2, ARRAY_MODE_LE_MIXED_DEF) => {
                    eval_array_tree_tile_multi_const::<2, ARRAY_MODE_LE_MIXED_DEF, M>
                }
                (2, ARRAY_MODE_LT_DEF_LEFT) => {
                    eval_array_tree_tile_multi_const::<2, ARRAY_MODE_LT_DEF_LEFT, M>
                }
                (2, ARRAY_MODE_LT_MIXED_DEF) => {
                    eval_array_tree_tile_multi_const::<2, ARRAY_MODE_LT_MIXED_DEF, M>
                }
                (2, _) => eval_array_tree_tile_multi_const::<2, ARRAY_MODE_MIXED, M>,
                (3, ARRAY_MODE_LE_DEF_LEFT) => {
                    eval_array_tree_tile_multi_const::<3, ARRAY_MODE_LE_DEF_LEFT, M>
                }
                (3, ARRAY_MODE_LE_MIXED_DEF) => {
                    eval_array_tree_tile_multi_const::<3, ARRAY_MODE_LE_MIXED_DEF, M>
                }
                (3, ARRAY_MODE_LT_DEF_LEFT) => {
                    eval_array_tree_tile_multi_const::<3, ARRAY_MODE_LT_DEF_LEFT, M>
                }
                (3, ARRAY_MODE_LT_MIXED_DEF) => {
                    eval_array_tree_tile_multi_const::<3, ARRAY_MODE_LT_MIXED_DEF, M>
                }
                (3, _) => eval_array_tree_tile_multi_const::<3, ARRAY_MODE_MIXED, M>,
                (4, ARRAY_MODE_LE_DEF_LEFT) => {
                    eval_array_tree_tile_multi_const::<4, ARRAY_MODE_LE_DEF_LEFT, M>
                }
                (4, ARRAY_MODE_LE_MIXED_DEF) => {
                    eval_array_tree_tile_multi_const::<4, ARRAY_MODE_LE_MIXED_DEF, M>
                }
                (4, ARRAY_MODE_LT_DEF_LEFT) => {
                    eval_array_tree_tile_multi_const::<4, ARRAY_MODE_LT_DEF_LEFT, M>
                }
                (4, ARRAY_MODE_LT_MIXED_DEF) => {
                    eval_array_tree_tile_multi_const::<4, ARRAY_MODE_LT_MIXED_DEF, M>
                }
                (4, _) => eval_array_tree_tile_multi_const::<4, ARRAY_MODE_MIXED, M>,
                (5, ARRAY_MODE_LE_DEF_LEFT) => {
                    eval_array_tree_tile_multi_const::<5, ARRAY_MODE_LE_DEF_LEFT, M>
                }
                (5, ARRAY_MODE_LE_MIXED_DEF) => {
                    eval_array_tree_tile_multi_const::<5, ARRAY_MODE_LE_MIXED_DEF, M>
                }
                (5, ARRAY_MODE_LT_DEF_LEFT) => {
                    eval_array_tree_tile_multi_const::<5, ARRAY_MODE_LT_DEF_LEFT, M>
                }
                (5, ARRAY_MODE_LT_MIXED_DEF) => {
                    eval_array_tree_tile_multi_const::<5, ARRAY_MODE_LT_MIXED_DEF, M>
                }
                (5, _) => eval_array_tree_tile_multi_const::<5, ARRAY_MODE_MIXED, M>,
                (_, ARRAY_MODE_LE_DEF_LEFT) => {
                    eval_array_tree_tile_multi_const::<6, ARRAY_MODE_LE_DEF_LEFT, M>
                }
                (_, ARRAY_MODE_LE_MIXED_DEF) => {
                    eval_array_tree_tile_multi_const::<6, ARRAY_MODE_LE_MIXED_DEF, M>
                }
                (_, ARRAY_MODE_LT_DEF_LEFT) => {
                    eval_array_tree_tile_multi_const::<6, ARRAY_MODE_LT_DEF_LEFT, M>
                }
                (_, ARRAY_MODE_LT_MIXED_DEF) => {
                    eval_array_tree_tile_multi_const::<6, ARRAY_MODE_LT_MIXED_DEF, M>
                }
                (_, _) => eval_array_tree_tile_multi_const::<6, ARRAY_MODE_MIXED, M>,
            };
        // SAFETY: Caller guarantees row/feature/channel bounds and validated `arr`.
        unsafe { eval_fn(arr, matrix, row_start, tile_out, num_outputs, out_idx) };
    } else if cont_mask == u64::MAX {
        let eval_fn: HybridDenseMultiFn<M> = match mode {
            ARRAY_MODE_LE_DEF_LEFT => {
                eval_hybrid_dense_tree_tile_multi::<ARRAY_MODE_LE_DEF_LEFT, NUM_CMP_LE, M>
            }
            ARRAY_MODE_LE_MIXED_DEF => {
                eval_hybrid_dense_tree_tile_multi::<ARRAY_MODE_LE_MIXED_DEF, NUM_CMP_LE, M>
            }
            ARRAY_MODE_LT_DEF_LEFT => {
                eval_hybrid_dense_tree_tile_multi::<ARRAY_MODE_LT_DEF_LEFT, NUM_CMP_LT, M>
            }
            ARRAY_MODE_LT_MIXED_DEF => {
                eval_hybrid_dense_tree_tile_multi::<ARRAY_MODE_LT_MIXED_DEF, NUM_CMP_LT, M>
            }
            _ => eval_hybrid_dense_tree_tile_multi::<ARRAY_MODE_MIXED, NUM_CMP_MIXED, M>,
        };
        // SAFETY: Caller guarantees row/feature/channel bounds and `cont_mask == u64::MAX`.
        unsafe {
            eval_fn(
                arr,
                cont_nodes,
                nodes,
                matrix,
                row_start,
                tile_out,
                num_outputs,
                out_idx,
            );
        }
    } else if cont_mask.count_ones() >= HYBRID_DENSE_FRONTIER_MIN_SLOTS {
        let eval_fn: HybridMostlyDenseMultiFn<M> = match mode {
            ARRAY_MODE_LE_DEF_LEFT => {
                eval_hybrid_mostly_dense_tree_tile_multi::<ARRAY_MODE_LE_DEF_LEFT, NUM_CMP_LE, M>
            }
            ARRAY_MODE_LE_MIXED_DEF => {
                eval_hybrid_mostly_dense_tree_tile_multi::<ARRAY_MODE_LE_MIXED_DEF, NUM_CMP_LE, M>
            }
            ARRAY_MODE_LT_DEF_LEFT => {
                eval_hybrid_mostly_dense_tree_tile_multi::<ARRAY_MODE_LT_DEF_LEFT, NUM_CMP_LT, M>
            }
            ARRAY_MODE_LT_MIXED_DEF => {
                eval_hybrid_mostly_dense_tree_tile_multi::<ARRAY_MODE_LT_MIXED_DEF, NUM_CMP_LT, M>
            }
            _ => eval_hybrid_mostly_dense_tree_tile_multi::<ARRAY_MODE_MIXED, NUM_CMP_MIXED, M>,
        };
        // SAFETY: Caller guarantees row/feature/channel bounds and validated `(arr, cont_nodes)`.
        unsafe {
            eval_fn(
                arr,
                cont_nodes,
                cont_mask,
                nodes,
                matrix,
                row_start,
                tile_out,
                num_outputs,
                out_idx,
            );
        }
    } else {
        let eval_fn: HybridSparseMultiFn<M> = match mode {
            ARRAY_MODE_LE_DEF_LEFT => {
                eval_hybrid_sparse_tree_tile_multi::<ARRAY_MODE_LE_DEF_LEFT, NUM_CMP_LE, M>
            }
            ARRAY_MODE_LE_MIXED_DEF => {
                eval_hybrid_sparse_tree_tile_multi::<ARRAY_MODE_LE_MIXED_DEF, NUM_CMP_LE, M>
            }
            ARRAY_MODE_LT_DEF_LEFT => {
                eval_hybrid_sparse_tree_tile_multi::<ARRAY_MODE_LT_DEF_LEFT, NUM_CMP_LT, M>
            }
            ARRAY_MODE_LT_MIXED_DEF => {
                eval_hybrid_sparse_tree_tile_multi::<ARRAY_MODE_LT_MIXED_DEF, NUM_CMP_LT, M>
            }
            _ => eval_hybrid_sparse_tree_tile_multi::<ARRAY_MODE_MIXED, NUM_CMP_MIXED, M>,
        };
        // SAFETY: Caller guarantees row/feature/channel bounds and validated `(arr, cont_nodes)`.
        unsafe {
            eval_fn(
                arr,
                cont_nodes,
                cont_mask,
                nodes,
                matrix,
                row_start,
                tile_out,
                num_outputs,
                out_idx,
                bufs,
            );
        }
    }
}

/// Dispatches one validated fast-numerical [`FlatTree`] (`<=`, `<`, or mixed) into output channel
/// `out_idx` of a multi-output tile (`num_outputs > 1`): 0-depth stump, AVX2 [`FlatArrayTreeF32`] /
/// Hybrid Top-6 (`f32`), [`FlatArrayTree`] (`1..=6`), Hybrid Top-6 + Tail (`max_depth > 6`), or
/// 8-row interleaved pointer chasing.
#[allow(unsafe_code, clippy::too_many_arguments)]
#[inline]
fn eval_numerical_tree_tile_multi<M: MatrixRows>(
    tree: &FlatTree,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
    scratch: &mut ArrayTreeScratch,
    simd_mode: PredictSimdMode,
) {
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 {
        return;
    }
    let nodes = tree.nodes();
    let max_depth = tree.max_depth();

    if max_depth == 0 {
        let leaf_val = nodes[0].threshold_or_value;
        for row_out in tile_out.chunks_exact_mut(num_outputs) {
            row_out[out_idx] += leaf_val;
        }
        return;
    }

    assert!(
        row_start
            .checked_add(tile_rows)
            .is_some_and(|end| end <= matrix.n_rows())
            && tree.n_features() <= matrix.feature_cols(),
        "validated numerical tile bounds violated"
    );

    let simd_lanes = simd_mode.simd_f32_lanes(matrix);
    if tile_rows >= flat_tree_min_simd_tile_rows(max_depth, tree.num_leaves(), simd_lanes) {
        let cmp_mode = tree_num_cmp_mode(tree);
        #[cfg(target_arch = "x86_64")]
        if let Some((data, n_cols)) = matrix.row_major_f32() {
            if simd_mode.has_avx512() && n_cols <= predict_avx512::AVX512_MAX_GATHER_COLS {
                if max_depth <= ARRAY_TREE_MAX_DEPTH as u32 {
                    predict_avx512::dispatch_multi(
                        scratch,
                        nodes,
                        max_depth as usize,
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                        num_outputs,
                        out_idx,
                    );
                } else {
                    predict_avx512::dispatch_hybrid_multi(
                        scratch,
                        nodes,
                        cmp_mode,
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                        num_outputs,
                        out_idx,
                    );
                }
                return;
            }
            if simd_mode.has_avx2() && n_cols <= (i32::MAX as usize) / 8 {
                if max_depth <= ARRAY_TREE_MAX_DEPTH as u32 {
                    avx2_array_f32::dispatch_multi(
                        scratch,
                        nodes,
                        max_depth as usize,
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                        num_outputs,
                        out_idx,
                    );
                } else {
                    avx2_array_f32::dispatch_hybrid_multi(
                        scratch,
                        nodes,
                        cmp_mode,
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                        num_outputs,
                        out_idx,
                    );
                }
                return;
            }
        }

        let (depth_tag, cont_mask, any_default_right) = if max_depth <= ARRAY_TREE_MAX_DEPTH as u32
        {
            let any_dr = scratch.load_from_flat_tree(nodes, max_depth as usize);
            (max_depth as u8, 0, any_dr)
        } else {
            let (cm, any_dr) = scratch.load_from_flat_tree_hybrid(nodes);
            ((ARRAY_TREE_MAX_DEPTH + 1) as u8, cm, any_dr)
        };
        let mode = select_array_mode(cmp_mode, any_default_right);
        let cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES] = scratch.src_nodes
            [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES]
            .try_into()
            .expect("depth-6 continuation slice has exact length ARRAY_TREE_MAX_LEAVES");
        let mut bufs = HybridSparseBuffers {
            tile_vals: &mut scratch.tile_vals,
            tail_rows: &mut scratch.tail_rows,
            tail_nodes: &mut scratch.tail_nodes,
        };
        // SAFETY: Upfront `assert!` proves row/feature bounds and `scratch` was populated from
        // validated `nodes`.
        unsafe {
            eval_loaded_general_tree_multi(
                &scratch.tree,
                cont_nodes,
                depth_tag,
                mode,
                cont_mask,
                nodes,
                matrix,
                row_start,
                tile_out,
                num_outputs,
                out_idx,
                &mut bufs,
            );
        }
        return;
    }

    // SAFETY: Upfront `assert!` proves row/feature bounds and `tree` is validated fast-numerical.
    unsafe {
        eval_pointer_tree_tile_multi_auto(tree, matrix, row_start, tile_out, num_outputs, out_idx)
    };
}

/// Returns `true` iff any tree in `trees` would materialize [`FlatArrayTree`] for a tile of
/// `tile_rows` rows on `simd_f32_lanes`.
#[inline]
fn any_tree_uses_array_scratch(
    trees: &[FlatTree],
    tile_rows: usize,
    simd_f32_lanes: usize,
) -> bool {
    if tile_rows < ARRAY_TREE_MIN_TILE_ROWS {
        return false;
    }
    if tile_rows >= ARRAY_TREE_MAX_MIN_TILE_ROWS {
        return trees.iter().any(|t| t.max_depth() > 0);
    }
    trees.iter().any(|t| {
        t.max_depth() > 0
            && tile_rows
                >= flat_tree_min_simd_tile_rows(t.max_depth(), t.num_leaves(), simd_f32_lanes)
    })
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(super) struct Avx2BatchTreeMeta {
    pub(super) tree_idx: usize,
    pub(super) depth_tag: u8,
    pub(super) any_default_right: bool,
    pub(super) tail_cmp_mode: u8,
    pub(super) cont_mask: u64,
}

#[cfg(target_arch = "x86_64")]
impl Avx2BatchTreeMeta {
    pub(super) const EMPTY: Self = Self {
        tree_idx: 0,
        depth_tag: 0,
        any_default_right: false,
        tail_cmp_mode: 0,
        cont_mask: 0,
    };
}

#[derive(Clone, Copy)]
struct GeneralBatchTreeMeta {
    tree_idx: usize,
    depth_tag: u8,
    mode: u8,
    cont_mask: u64,
}

impl GeneralBatchTreeMeta {
    const EMPTY: Self = Self {
        tree_idx: 0,
        depth_tag: 0,
        mode: 0,
        cont_mask: 0,
    };
}

/// Evaluates one small scalar (`num_outputs == 1`) tile directly via stump/8-row pointer chasing
/// without initializing [`ArrayTreeScratch`] on the stack.
#[allow(unsafe_code, clippy::too_many_arguments)]
fn eval_tile_scalar_numerical_pointer_only<M: MatrixRows>(
    trees: &[FlatTree],
    base_score: f64,
    post_transform: PostTransform,
    raw_margin: bool,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    simd_mode: PredictSimdMode,
) {
    let tile_rows = tile_out.len();
    if tile_rows == 0 {
        return;
    }
    tile_out.fill(base_score);

    assert!(
        row_start
            .checked_add(tile_rows)
            .is_some_and(|end| end <= matrix.n_rows()),
        "validated numerical tile row bounds violated"
    );

    #[cfg(target_arch = "x86_64")]
    let rm_f32_no_nan = tile_rows >= 8
        && matrix.row_major_f32().is_some_and(|(data, n_cols)| {
            let slice = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
            if simd_mode.has_avx512() {
                !predict_avx512::slice_has_nan_f32(slice)
            } else if simd_mode.has_avx2() {
                !avx2_array_f32::slice_has_nan_f32(slice)
            } else {
                false
            }
        });
    #[cfg(not(target_arch = "x86_64"))]
    let rm_f32_no_nan = {
        let _ = simd_mode;
        false
    };

    if rm_f32_no_nan {
        for tree in trees {
            let nodes = tree.nodes();
            if tree.max_depth() == 0 {
                let leaf_val = nodes[0].threshold_or_value;
                for acc in tile_out.iter_mut() {
                    *acc += leaf_val;
                }
            } else {
                assert!(
                    tree.n_features() <= matrix.feature_cols(),
                    "validated numerical tile feature bounds violated"
                );
                // SAFETY: Upfront `assert!`s prove row/feature bounds, `tree` is validated
                // fast-numerical, and `rm_f32_no_nan` verified zero `NaN`s in this tile.
                unsafe {
                    eval_pointer_tree_tile_scalar_auto_mode::<true, _>(
                        tree, matrix, row_start, tile_out,
                    )
                };
            }
        }
    } else {
        for tree in trees {
            let nodes = tree.nodes();
            if tree.max_depth() == 0 {
                let leaf_val = nodes[0].threshold_or_value;
                for acc in tile_out.iter_mut() {
                    *acc += leaf_val;
                }
            } else {
                assert!(
                    tree.n_features() <= matrix.feature_cols(),
                    "validated numerical tile feature bounds violated"
                );
                // SAFETY: Upfront `assert!`s prove row/feature bounds and `tree` is validated fast-numerical.
                unsafe { eval_pointer_tree_tile_scalar_auto(tree, matrix, row_start, tile_out) };
            }
        }
    }

    if !raw_margin {
        apply_post_transform_scalar(post_transform, tile_out);
    }
}

/// Evaluates one small multi-output (`num_outputs > 1`) tile directly via stump/8-row pointer
/// chasing without initializing [`ArrayTreeScratch`] on the stack.
#[allow(unsafe_code)]
fn eval_tile_multi_numerical_pointer_only<M: MatrixRows>(
    trees: &[FlatTree],
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
) {
    let num_outputs = base_scores.len();
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 {
        return;
    }
    for row_slice in tile_out.chunks_exact_mut(num_outputs) {
        row_slice.copy_from_slice(base_scores);
    }

    assert!(
        row_start
            .checked_add(tile_rows)
            .is_some_and(|end| end <= matrix.n_rows()),
        "validated numerical tile row bounds violated"
    );

    for (tree_idx, tree) in trees.iter().enumerate() {
        let out_idx = tree_idx % num_outputs;
        let nodes = tree.nodes();
        if tree.max_depth() == 0 {
            let leaf_val = nodes[0].threshold_or_value;
            for row_out in tile_out.chunks_exact_mut(num_outputs) {
                row_out[out_idx] += leaf_val;
            }
        } else {
            assert!(
                tree.n_features() <= matrix.feature_cols(),
                "validated numerical tile feature bounds violated"
            );
            // SAFETY: Upfront `assert!`s prove row/feature bounds and `tree` is validated fast-numerical.
            unsafe {
                eval_pointer_tree_tile_multi_auto(
                    tree,
                    matrix,
                    row_start,
                    tile_out,
                    num_outputs,
                    out_idx,
                );
            }
        }
    }

    if !raw_margin {
        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
            apply_post_transform_row(post_transform, row_slice);
        }
    }
}

/// Evaluates one worker chunk / row tile for a scalar (`num_outputs == 1`), pure-numerical
/// ensemble in exact ascending tree order (`0`-ULP parity with single-row evaluation).
///
/// Materializes each tree's [`FlatArrayTreeF32`] / [`FlatArrayTree`] and Top-6 `cont_nodes` table
/// at most once across the entire `tile_out` chunk while sweeping L1d-sized `sub_tile` row blocks
/// across batches of loaded trees.
#[allow(unsafe_code, clippy::too_many_arguments)]
fn eval_tile_scalar_numerical<M: MatrixRows>(
    trees: &[FlatTree],
    base_score: f64,
    post_transform: PostTransform,
    raw_margin: bool,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    scratch: &mut ArrayTreeScratch,
    simd_mode: PredictSimdMode,
) {
    let tile_rows = tile_out.len();
    if tile_rows == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if trees.len() >= 2
        && let Some((data, n_cols)) = matrix.row_major_f32()
        && tile_rows >= ARRAY_TREE_MAX_MIN_TILE_ROWS
        && simd_mode.has_avx512()
        && n_cols <= predict_avx512::AVX512_MAX_GATHER_COLS
    {
        predict_avx512::eval_tile_scalar_avx512(
            trees,
            base_score,
            post_transform,
            raw_margin,
            data,
            n_cols,
            row_start,
            tile_out,
            scratch,
        );
        return;
    }

    tile_out.fill(base_score);

    #[cfg(target_arch = "x86_64")]
    if trees.len() >= 2
        && let Some((data, n_cols)) = matrix.row_major_f32()
        && n_cols <= (i32::MAX as usize) / 8
        && tile_rows >= ARRAY_TREE_MAX_MIN_TILE_ROWS
        && simd_mode.has_avx2()
    {
        let sub_tile = avx2_f32_l1d_sub_tile(n_cols, 1);
        assert!(
            row_start
                .checked_add(tile_rows)
                .is_some_and(|end| end <= matrix.n_rows()),
            "validated numerical tile row bounds violated"
        );
        let chunk_has_nan = avx2_array_f32::slice_has_nan_f32(
            &data[row_start * n_cols..(row_start + tile_rows) * n_cols],
        );
        let mut batch_trees = [const { FlatArrayTreeF32::empty() }; AVX2_F32_TREE_BATCH];
        let mut batch_cont = [[0u32; ARRAY_TREE_MAX_LEAVES]; AVX2_F32_TREE_BATCH];
        let mut batch_meta = [Avx2BatchTreeMeta::EMPTY; AVX2_F32_TREE_BATCH];
        let mut t_idx = 0usize;
        while t_idx < trees.len() {
            if trees[t_idx].max_depth() >= 1 {
                let mut batch_len = 0usize;
                let mut batch_bytes = 0usize;
                while batch_len < AVX2_F32_TREE_BATCH && t_idx + batch_len < trees.len() {
                    let tree_idx = t_idx + batch_len;
                    let tree = &trees[tree_idx];
                    let d = tree.max_depth();
                    if d == 0 {
                        break;
                    }
                    let next_bytes =
                        tree_batch_active_bytes(tree, core::mem::size_of::<FlatArrayTreeF32>(), 0);
                    if batch_len > 0
                        && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                    {
                        break;
                    }
                    assert!(
                        tree.n_features() <= n_cols,
                        "validated numerical tile feature bounds violated"
                    );
                    if d <= ARRAY_TREE_MAX_DEPTH as u32 {
                        let any_dr = if !chunk_has_nan {
                            match tree_num_cmp_mode(tree) {
                                // SAFETY: `tree` is validated fast-numerical with `1 <= d <= 6`.
                                NUM_CMP_LE => unsafe {
                                    batch_trees[batch_len]
                                        .load_from_flat_tree_fast::<NUM_CMP_LE, true>(
                                            tree.nodes(),
                                            d as usize,
                                            &mut scratch.src_nodes,
                                        )
                                },
                                // SAFETY: Same contract.
                                NUM_CMP_LT => unsafe {
                                    batch_trees[batch_len]
                                        .load_from_flat_tree_fast::<NUM_CMP_LT, true>(
                                            tree.nodes(),
                                            d as usize,
                                            &mut scratch.src_nodes,
                                        )
                                },
                                // SAFETY: Same contract.
                                _ => unsafe {
                                    batch_trees[batch_len]
                                        .load_from_flat_tree_fast::<NUM_CMP_MIXED, true>(
                                            tree.nodes(),
                                            d as usize,
                                            &mut scratch.src_nodes,
                                        )
                                },
                            }
                        } else {
                            batch_trees[batch_len].load_from_flat_tree(
                                tree.nodes(),
                                d as usize,
                                &mut scratch.src_nodes,
                            )
                        };
                        batch_meta[batch_len] = Avx2BatchTreeMeta {
                            tree_idx,
                            depth_tag: d as u8,
                            any_default_right: any_dr && chunk_has_nan,
                            tail_cmp_mode: 0,
                            cont_mask: 0,
                        };
                    } else {
                        let cmp_mode = tree_num_cmp_mode(tree);
                        let (cont_mask, any_dr) = if !chunk_has_nan {
                            match cmp_mode {
                                // SAFETY: `tree` is validated fast-numerical with `d > 6`.
                                NUM_CMP_LE => unsafe {
                                    batch_trees[batch_len]
                                        .load_from_flat_tree_hybrid_fast::<NUM_CMP_LE, true>(
                                            tree.nodes(),
                                            &mut scratch.src_nodes,
                                            &mut batch_cont[batch_len],
                                        )
                                },
                                // SAFETY: Same contract.
                                NUM_CMP_LT => unsafe {
                                    batch_trees[batch_len]
                                        .load_from_flat_tree_hybrid_fast::<NUM_CMP_LT, true>(
                                            tree.nodes(),
                                            &mut scratch.src_nodes,
                                            &mut batch_cont[batch_len],
                                        )
                                },
                                // SAFETY: Same contract.
                                _ => unsafe {
                                    batch_trees[batch_len]
                                        .load_from_flat_tree_hybrid_fast::<NUM_CMP_MIXED, true>(
                                            tree.nodes(),
                                            &mut scratch.src_nodes,
                                            &mut batch_cont[batch_len],
                                        )
                                },
                            }
                        } else {
                            let (cm, adr) = batch_trees[batch_len]
                                .load_from_flat_tree_hybrid(tree.nodes(), &mut scratch.src_nodes);
                            batch_cont[batch_len].copy_from_slice(
                                &scratch.src_nodes
                                    [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES],
                            );
                            (cm, adr)
                        };
                        batch_meta[batch_len] = Avx2BatchTreeMeta {
                            tree_idx,
                            depth_tag: (ARRAY_TREE_MAX_DEPTH + 1) as u8,
                            any_default_right: any_dr && chunk_has_nan,
                            tail_cmp_mode: cmp_mode,
                            cont_mask,
                        };
                    }
                    batch_bytes = batch_bytes.saturating_add(next_bytes);
                    batch_len += 1;
                }
                if batch_len == 1 {
                    let meta = batch_meta[0];
                    if (meta.depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
                        avx2_array_f32::eval_loaded_scalar(
                            &batch_trees[0],
                            meta.depth_tag as usize,
                            meta.any_default_right,
                            data,
                            n_cols,
                            row_start,
                            tile_out,
                        );
                    } else {
                        let tree = &trees[meta.tree_idx];
                        avx2_array_f32::eval_loaded_hybrid_scalar_mode(
                            &batch_trees[0],
                            &batch_cont[0],
                            meta.cont_mask,
                            meta.any_default_right,
                            !chunk_has_nan,
                            meta.tail_cmp_mode,
                            tree.n_features(),
                            tree.nodes(),
                            data,
                            n_cols,
                            row_start,
                            tile_out,
                            &mut scratch.tile_vals,
                            &mut scratch.tail_rows,
                            &mut scratch.tail_nodes,
                        );
                    }
                } else if tile_rows <= sub_tile {
                    for b in 0..batch_len {
                        let meta = batch_meta[b];
                        if (meta.depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
                            avx2_array_f32::eval_loaded_scalar(
                                &batch_trees[b],
                                meta.depth_tag as usize,
                                meta.any_default_right,
                                data,
                                n_cols,
                                row_start,
                                tile_out,
                            );
                        } else {
                            let tree = &trees[meta.tree_idx];
                            avx2_array_f32::eval_loaded_hybrid_scalar_mode(
                                &batch_trees[b],
                                &batch_cont[b],
                                meta.cont_mask,
                                meta.any_default_right,
                                !chunk_has_nan,
                                meta.tail_cmp_mode,
                                tree.n_features(),
                                tree.nodes(),
                                data,
                                n_cols,
                                row_start,
                                tile_out,
                                &mut scratch.tile_vals,
                                &mut scratch.tail_rows,
                                &mut scratch.tail_nodes,
                            );
                        }
                    }
                } else {
                    let mut sub_off = 0usize;
                    while sub_off < tile_rows {
                        let sub_len = (tile_rows - sub_off).min(sub_tile);
                        let sub_out = &mut tile_out[sub_off..sub_off + sub_len];
                        for b in 0..batch_len {
                            let meta = batch_meta[b];
                            if (meta.depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
                                avx2_array_f32::eval_loaded_scalar(
                                    &batch_trees[b],
                                    meta.depth_tag as usize,
                                    meta.any_default_right,
                                    data,
                                    n_cols,
                                    row_start + sub_off,
                                    sub_out,
                                );
                            } else {
                                let tree = &trees[meta.tree_idx];
                                avx2_array_f32::eval_loaded_hybrid_scalar_mode(
                                    &batch_trees[b],
                                    &batch_cont[b],
                                    meta.cont_mask,
                                    meta.any_default_right,
                                    !chunk_has_nan,
                                    meta.tail_cmp_mode,
                                    tree.n_features(),
                                    tree.nodes(),
                                    data,
                                    n_cols,
                                    row_start + sub_off,
                                    sub_out,
                                    &mut scratch.tile_vals,
                                    &mut scratch.tail_rows,
                                    &mut scratch.tail_nodes,
                                );
                            }
                        }
                        sub_off += sub_len;
                    }
                }
                t_idx += batch_len;
            } else {
                let leaf_val = trees[t_idx].nodes()[0].threshold_or_value;
                for acc in tile_out.iter_mut() {
                    *acc += leaf_val;
                }
                t_idx += 1;
            }
        }
        if !raw_margin {
            apply_post_transform_scalar(post_transform, tile_out);
        }
        return;
    }

    let gen_sub_tile = general_l1d_sub_tile(matrix.feature_cols(), 1);
    if trees.len() >= 2 && tile_rows > gen_sub_tile && tile_rows >= ARRAY_TREE_MAX_MIN_TILE_ROWS {
        assert!(
            row_start
                .checked_add(tile_rows)
                .is_some_and(|end| end <= matrix.n_rows()),
            "validated numerical tile row bounds violated"
        );
        let mut batch_trees = [const { FlatArrayTree::empty() }; GENERAL_TREE_BATCH];
        let mut batch_cont = [[0u32; ARRAY_TREE_MAX_LEAVES]; GENERAL_TREE_BATCH];
        let mut batch_meta = [GeneralBatchTreeMeta::EMPTY; GENERAL_TREE_BATCH];
        let mut t_idx = 0usize;
        while t_idx < trees.len() {
            if trees[t_idx].max_depth() >= 1 {
                let mut batch_len = 0usize;
                let mut batch_bytes = 0usize;
                while batch_len < GENERAL_TREE_BATCH && t_idx + batch_len < trees.len() {
                    let tree_idx = t_idx + batch_len;
                    let tree = &trees[tree_idx];
                    let d = tree.max_depth();
                    if d == 0 {
                        break;
                    }
                    let next_bytes =
                        tree_batch_active_bytes(tree, core::mem::size_of::<FlatArrayTree>(), 0);
                    if batch_len > 0
                        && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                    {
                        break;
                    }
                    assert!(
                        tree.n_features() <= matrix.feature_cols(),
                        "validated numerical tile feature bounds violated"
                    );
                    let cmp_mode = tree_num_cmp_mode(tree);
                    let (depth_tag, cont_mask, any_dr) = if d <= ARRAY_TREE_MAX_DEPTH as u32 {
                        let any_dr = batch_trees[batch_len].load_from_flat_tree(
                            tree.nodes(),
                            d as usize,
                            &mut scratch.src_nodes,
                        );
                        (d as u8, 0, any_dr)
                    } else {
                        let (cm, any_dr) = batch_trees[batch_len]
                            .load_from_flat_tree_hybrid(tree.nodes(), &mut scratch.src_nodes);
                        batch_cont[batch_len].copy_from_slice(
                            &scratch.src_nodes
                                [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES],
                        );
                        ((ARRAY_TREE_MAX_DEPTH + 1) as u8, cm, any_dr)
                    };
                    batch_meta[batch_len] = GeneralBatchTreeMeta {
                        tree_idx,
                        depth_tag,
                        mode: select_array_mode(cmp_mode, any_dr),
                        cont_mask,
                    };
                    batch_bytes = batch_bytes.saturating_add(next_bytes);
                    batch_len += 1;
                }
                let mut bufs = HybridSparseBuffers {
                    tile_vals: &mut scratch.tile_vals,
                    tail_rows: &mut scratch.tail_rows,
                    tail_nodes: &mut scratch.tail_nodes,
                };
                if batch_len == 1 {
                    let meta = batch_meta[0];
                    // SAFETY: Upfront `assert!`s prove row/feature bounds across `tile_rows` and
                    // `batch_trees[0]` / `batch_cont[0]` were populated from validated `trees[meta.tree_idx]`.
                    unsafe {
                        eval_loaded_general_tree_scalar(
                            &batch_trees[0],
                            &batch_cont[0],
                            meta.depth_tag,
                            meta.mode,
                            meta.cont_mask,
                            trees[meta.tree_idx].nodes(),
                            matrix,
                            row_start,
                            tile_out,
                            &mut bufs,
                        );
                    }
                } else {
                    let mut sub_off = 0usize;
                    while sub_off < tile_rows {
                        let sub_len = (tile_rows - sub_off).min(gen_sub_tile);
                        let sub_out = &mut tile_out[sub_off..sub_off + sub_len];
                        for b in 0..batch_len {
                            let meta = batch_meta[b];
                            // SAFETY: Upfront `assert!`s prove row/feature bounds across `tile_rows`
                            // and `batch_trees[b]` / `batch_cont[b]` were populated from validated
                            // `trees[meta.tree_idx]`.
                            unsafe {
                                eval_loaded_general_tree_scalar(
                                    &batch_trees[b],
                                    &batch_cont[b],
                                    meta.depth_tag,
                                    meta.mode,
                                    meta.cont_mask,
                                    trees[meta.tree_idx].nodes(),
                                    matrix,
                                    row_start + sub_off,
                                    sub_out,
                                    &mut bufs,
                                );
                            }
                        }
                        sub_off += sub_len;
                    }
                }
                t_idx += batch_len;
            } else {
                let leaf_val = trees[t_idx].nodes()[0].threshold_or_value;
                for acc in tile_out.iter_mut() {
                    *acc += leaf_val;
                }
                t_idx += 1;
            }
        }
        if !raw_margin {
            apply_post_transform_scalar(post_transform, tile_out);
        }
        return;
    }

    for tree_tile in trees.chunks(INFER_TREE_TILE) {
        for tree in tree_tile {
            eval_numerical_tree_tile_scalar(tree, matrix, row_start, tile_out, scratch, simd_mode);
        }
    }

    if !raw_margin {
        apply_post_transform_scalar(post_transform, tile_out);
    }
}

/// Evaluates one worker chunk / row tile for a multi-output (`num_outputs > 1`), pure-numerical
/// ensemble in exact ascending tree order (`0`-ULP parity with single-row evaluation).
#[allow(unsafe_code, clippy::too_many_arguments)]
fn eval_tile_multi_numerical<M: MatrixRows>(
    trees: &[FlatTree],
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    scratch: &mut ArrayTreeScratch,
    simd_mode: PredictSimdMode,
) {
    let num_outputs = base_scores.len();
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if trees.len() >= 2
        && let Some((data, n_cols)) = matrix.row_major_f32()
        && tile_rows >= ARRAY_TREE_MAX_MIN_TILE_ROWS
        && simd_mode.has_avx512()
        && n_cols <= predict_avx512::AVX512_MAX_GATHER_COLS
    {
        predict_avx512::eval_tile_multi_avx512(
            trees,
            base_scores,
            post_transform,
            raw_margin,
            data,
            n_cols,
            row_start,
            tile_out,
            scratch,
        );
        return;
    }

    for row_slice in tile_out.chunks_exact_mut(num_outputs) {
        row_slice.copy_from_slice(base_scores);
    }

    #[cfg(target_arch = "x86_64")]
    if trees.len() >= 2
        && let Some((data, n_cols)) = matrix.row_major_f32()
        && n_cols <= (i32::MAX as usize) / 8
        && tile_rows > avx2_f32_l1d_sub_tile(n_cols, num_outputs)
        && tile_rows >= ARRAY_TREE_MAX_MIN_TILE_ROWS
        && simd_mode.has_avx2()
    {
        let sub_tile = avx2_f32_l1d_sub_tile(n_cols, num_outputs);
        assert!(
            row_start
                .checked_add(tile_rows)
                .is_some_and(|end| end <= matrix.n_rows()),
            "validated numerical tile row bounds violated"
        );
        let chunk_has_nan = avx2_array_f32::slice_has_nan_f32(
            &data[row_start * n_cols..(row_start + tile_rows) * n_cols],
        );
        let mut batch_trees = [const { FlatArrayTreeF32::empty() }; AVX2_F32_TREE_BATCH];
        let mut batch_cont = [[0u32; ARRAY_TREE_MAX_LEAVES]; AVX2_F32_TREE_BATCH];
        let mut batch_meta = [Avx2BatchTreeMeta::EMPTY; AVX2_F32_TREE_BATCH];
        let mut t_idx = 0usize;
        while t_idx < trees.len() {
            if trees[t_idx].max_depth() >= 1 {
                let mut batch_len = 0usize;
                let mut batch_bytes = 0usize;
                while batch_len < AVX2_F32_TREE_BATCH && t_idx + batch_len < trees.len() {
                    let tree_idx = t_idx + batch_len;
                    let tree = &trees[tree_idx];
                    let d = tree.max_depth();
                    if d == 0 {
                        break;
                    }
                    let next_bytes =
                        tree_batch_active_bytes(tree, core::mem::size_of::<FlatArrayTreeF32>(), 0);
                    if batch_len > 0
                        && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                    {
                        break;
                    }
                    assert!(
                        tree.n_features() <= n_cols,
                        "validated numerical tile feature bounds violated"
                    );
                    if d <= ARRAY_TREE_MAX_DEPTH as u32 {
                        let any_dr = if !chunk_has_nan {
                            match tree_num_cmp_mode(tree) {
                                // SAFETY: `tree` is validated fast-numerical with `1 <= d <= 6`.
                                NUM_CMP_LE => unsafe {
                                    batch_trees[batch_len]
                                        .load_from_flat_tree_fast::<NUM_CMP_LE, true>(
                                            tree.nodes(),
                                            d as usize,
                                            &mut scratch.src_nodes,
                                        )
                                },
                                // SAFETY: Same contract.
                                NUM_CMP_LT => unsafe {
                                    batch_trees[batch_len]
                                        .load_from_flat_tree_fast::<NUM_CMP_LT, true>(
                                            tree.nodes(),
                                            d as usize,
                                            &mut scratch.src_nodes,
                                        )
                                },
                                // SAFETY: Same contract.
                                _ => unsafe {
                                    batch_trees[batch_len]
                                        .load_from_flat_tree_fast::<NUM_CMP_MIXED, true>(
                                            tree.nodes(),
                                            d as usize,
                                            &mut scratch.src_nodes,
                                        )
                                },
                            }
                        } else {
                            batch_trees[batch_len].load_from_flat_tree(
                                tree.nodes(),
                                d as usize,
                                &mut scratch.src_nodes,
                            )
                        };
                        batch_meta[batch_len] = Avx2BatchTreeMeta {
                            tree_idx,
                            depth_tag: d as u8,
                            any_default_right: any_dr && chunk_has_nan,
                            tail_cmp_mode: 0,
                            cont_mask: 0,
                        };
                    } else {
                        let (cont_mask, any_dr) = batch_trees[batch_len]
                            .load_from_flat_tree_hybrid(tree.nodes(), &mut scratch.src_nodes);
                        batch_cont[batch_len].copy_from_slice(
                            &scratch.src_nodes
                                [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES],
                        );
                        batch_meta[batch_len] = Avx2BatchTreeMeta {
                            tree_idx,
                            depth_tag: (ARRAY_TREE_MAX_DEPTH + 1) as u8,
                            any_default_right: any_dr && chunk_has_nan,
                            tail_cmp_mode: tree_num_cmp_mode(tree),
                            cont_mask,
                        };
                    }
                    batch_bytes = batch_bytes.saturating_add(next_bytes);
                    batch_len += 1;
                }
                if batch_len == 1 {
                    let meta = batch_meta[0];
                    let out_idx = meta.tree_idx % num_outputs;
                    if (meta.depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
                        avx2_array_f32::eval_loaded_multi(
                            &batch_trees[0],
                            meta.depth_tag as usize,
                            meta.any_default_right,
                            data,
                            n_cols,
                            row_start,
                            tile_out,
                            num_outputs,
                            out_idx,
                        );
                    } else {
                        avx2_array_f32::eval_loaded_hybrid_multi(
                            &batch_trees[0],
                            &batch_cont[0],
                            meta.cont_mask,
                            meta.any_default_right,
                            meta.tail_cmp_mode,
                            trees[meta.tree_idx].nodes(),
                            data,
                            n_cols,
                            row_start,
                            tile_out,
                            num_outputs,
                            out_idx,
                            &mut scratch.tile_vals,
                            &mut scratch.tail_rows,
                            &mut scratch.tail_nodes,
                        );
                    }
                } else {
                    let mut sub_off = 0usize;
                    while sub_off < tile_rows {
                        let sub_len = (tile_rows - sub_off).min(sub_tile);
                        let sub_out =
                            &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                        for b in 0..batch_len {
                            let meta = batch_meta[b];
                            let out_idx = meta.tree_idx % num_outputs;
                            if (meta.depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
                                avx2_array_f32::eval_loaded_multi(
                                    &batch_trees[b],
                                    meta.depth_tag as usize,
                                    meta.any_default_right,
                                    data,
                                    n_cols,
                                    row_start + sub_off,
                                    sub_out,
                                    num_outputs,
                                    out_idx,
                                );
                            } else {
                                avx2_array_f32::eval_loaded_hybrid_multi(
                                    &batch_trees[b],
                                    &batch_cont[b],
                                    meta.cont_mask,
                                    meta.any_default_right,
                                    meta.tail_cmp_mode,
                                    trees[meta.tree_idx].nodes(),
                                    data,
                                    n_cols,
                                    row_start + sub_off,
                                    sub_out,
                                    num_outputs,
                                    out_idx,
                                    &mut scratch.tile_vals,
                                    &mut scratch.tail_rows,
                                    &mut scratch.tail_nodes,
                                );
                            }
                        }
                        sub_off += sub_len;
                    }
                }
                t_idx += batch_len;
            } else {
                let out_idx = t_idx % num_outputs;
                let leaf_val = trees[t_idx].nodes()[0].threshold_or_value;
                for row_out in tile_out.chunks_exact_mut(num_outputs) {
                    row_out[out_idx] += leaf_val;
                }
                t_idx += 1;
            }
        }
        if !raw_margin {
            for row_slice in tile_out.chunks_exact_mut(num_outputs) {
                apply_post_transform_row(post_transform, row_slice);
            }
        }
        return;
    }

    let gen_sub_tile = general_l1d_sub_tile(matrix.feature_cols(), num_outputs);
    if trees.len() >= 2 && tile_rows > gen_sub_tile && tile_rows >= ARRAY_TREE_MAX_MIN_TILE_ROWS {
        assert!(
            row_start
                .checked_add(tile_rows)
                .is_some_and(|end| end <= matrix.n_rows()),
            "validated numerical tile row bounds violated"
        );
        let mut batch_trees = [const { FlatArrayTree::empty() }; GENERAL_TREE_BATCH];
        let mut batch_cont = [[0u32; ARRAY_TREE_MAX_LEAVES]; GENERAL_TREE_BATCH];
        let mut batch_meta = [GeneralBatchTreeMeta::EMPTY; GENERAL_TREE_BATCH];
        let mut t_idx = 0usize;
        while t_idx < trees.len() {
            if trees[t_idx].max_depth() >= 1 {
                let mut batch_len = 0usize;
                let mut batch_bytes = 0usize;
                while batch_len < GENERAL_TREE_BATCH && t_idx + batch_len < trees.len() {
                    let tree_idx = t_idx + batch_len;
                    let tree = &trees[tree_idx];
                    let d = tree.max_depth();
                    if d == 0 {
                        break;
                    }
                    let next_bytes =
                        tree_batch_active_bytes(tree, core::mem::size_of::<FlatArrayTree>(), 0);
                    if batch_len > 0
                        && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                    {
                        break;
                    }
                    assert!(
                        tree.n_features() <= matrix.feature_cols(),
                        "validated numerical tile feature bounds violated"
                    );
                    let cmp_mode = tree_num_cmp_mode(tree);
                    let (depth_tag, cont_mask, any_dr) = if d <= ARRAY_TREE_MAX_DEPTH as u32 {
                        let any_dr = batch_trees[batch_len].load_from_flat_tree(
                            tree.nodes(),
                            d as usize,
                            &mut scratch.src_nodes,
                        );
                        (d as u8, 0, any_dr)
                    } else {
                        let (cm, any_dr) = batch_trees[batch_len]
                            .load_from_flat_tree_hybrid(tree.nodes(), &mut scratch.src_nodes);
                        batch_cont[batch_len].copy_from_slice(
                            &scratch.src_nodes
                                [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES],
                        );
                        ((ARRAY_TREE_MAX_DEPTH + 1) as u8, cm, any_dr)
                    };
                    batch_meta[batch_len] = GeneralBatchTreeMeta {
                        tree_idx,
                        depth_tag,
                        mode: select_array_mode(cmp_mode, any_dr),
                        cont_mask,
                    };
                    batch_bytes = batch_bytes.saturating_add(next_bytes);
                    batch_len += 1;
                }
                let mut bufs = HybridSparseBuffers {
                    tile_vals: &mut scratch.tile_vals,
                    tail_rows: &mut scratch.tail_rows,
                    tail_nodes: &mut scratch.tail_nodes,
                };
                if batch_len == 1 {
                    let meta = batch_meta[0];
                    let out_idx = meta.tree_idx % num_outputs;
                    // SAFETY: Upfront `assert!`s prove row/feature/channel bounds across `tile_rows`
                    // and `batch_trees[0]` / `batch_cont[0]` were populated from validated `trees[meta.tree_idx]`.
                    unsafe {
                        eval_loaded_general_tree_multi(
                            &batch_trees[0],
                            &batch_cont[0],
                            meta.depth_tag,
                            meta.mode,
                            meta.cont_mask,
                            trees[meta.tree_idx].nodes(),
                            matrix,
                            row_start,
                            tile_out,
                            num_outputs,
                            out_idx,
                            &mut bufs,
                        );
                    }
                } else {
                    let mut sub_off = 0usize;
                    while sub_off < tile_rows {
                        let sub_len = (tile_rows - sub_off).min(gen_sub_tile);
                        let sub_out =
                            &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                        for b in 0..batch_len {
                            let meta = batch_meta[b];
                            let out_idx = meta.tree_idx % num_outputs;
                            // SAFETY: Upfront `assert!`s prove row/feature/channel bounds across
                            // `tile_rows` and `batch_trees[b]` / `batch_cont[b]` were populated from
                            // validated `trees[meta.tree_idx]`.
                            unsafe {
                                eval_loaded_general_tree_multi(
                                    &batch_trees[b],
                                    &batch_cont[b],
                                    meta.depth_tag,
                                    meta.mode,
                                    meta.cont_mask,
                                    trees[meta.tree_idx].nodes(),
                                    matrix,
                                    row_start + sub_off,
                                    sub_out,
                                    num_outputs,
                                    out_idx,
                                    &mut bufs,
                                );
                            }
                        }
                        sub_off += sub_len;
                    }
                }
                t_idx += batch_len;
            } else {
                let out_idx = t_idx % num_outputs;
                let leaf_val = trees[t_idx].nodes()[0].threshold_or_value;
                for row_out in tile_out.chunks_exact_mut(num_outputs) {
                    row_out[out_idx] += leaf_val;
                }
                t_idx += 1;
            }
        }
        if !raw_margin {
            for row_slice in tile_out.chunks_exact_mut(num_outputs) {
                apply_post_transform_row(post_transform, row_slice);
            }
        }
        return;
    }

    for (tile_idx, tree_tile) in trees.chunks(INFER_TREE_TILE).enumerate() {
        let tree_base = tile_idx * INFER_TREE_TILE;
        for (local_t, tree) in tree_tile.iter().enumerate() {
            let out_idx = (tree_base + local_t) % num_outputs;
            eval_numerical_tree_tile_multi(
                tree,
                matrix,
                row_start,
                tile_out,
                num_outputs,
                out_idx,
                scratch,
                simd_mode,
            );
        }
    }

    if !raw_margin {
        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
            apply_post_transform_row(post_transform, row_slice);
        }
    }
}

/// Evaluates one row tile for an ensemble containing at least one categorical split.
///
/// Pure-numerical trees (`!tree.has_categorical_splits()`) still dispatch through the fast
/// stump / [`FlatArrayTree`] / 8-row numerical path, while categorical trees evaluate per-row
/// and record the lexicographically earliest failing global row in `earliest_err_row`.
#[allow(clippy::too_many_arguments)]
fn eval_tile_categorical<M: MatrixRows>(
    trees: &[FlatTree],
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    matrix: &M,
    tile_row_start: usize,
    global_row_start: usize,
    tile_out: &mut [f64],
    earliest_err_row: &AtomicUsize,
    scratch: &mut ArrayTreeScratch,
    simd_mode: PredictSimdMode,
) {
    let num_outputs = base_scores.len();
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 {
        return;
    }
    if global_row_start >= earliest_err_row.load(Ordering::Relaxed) {
        return;
    }

    if num_outputs == 1 {
        tile_out.fill(base_scores[0]);
    } else {
        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
            row_slice.copy_from_slice(base_scores);
        }
    }

    let mut active_rows = tile_rows;
    for (tree_idx, tree) in trees.iter().enumerate() {
        let global_err = earliest_err_row.load(Ordering::Relaxed);
        if global_err != usize::MAX {
            if global_row_start >= global_err {
                return;
            }
            let cap = global_err - global_row_start;
            if cap < active_rows {
                active_rows = cap;
            }
            if active_rows == 0 {
                return;
            }
        }

        if tree.is_fast_numerical() {
            // Once any thread records a categorical error, the batch call will return Err and
            // pure-numerical trees cannot discover an earlier failing row.
            if global_err != usize::MAX {
                continue;
            }
            if num_outputs == 1 {
                eval_numerical_tree_tile_scalar(
                    tree,
                    matrix,
                    tile_row_start,
                    &mut tile_out[..active_rows],
                    scratch,
                    simd_mode,
                );
            } else {
                eval_numerical_tree_tile_multi(
                    tree,
                    matrix,
                    tile_row_start,
                    &mut tile_out[..active_rows * num_outputs],
                    num_outputs,
                    tree_idx % num_outputs,
                    scratch,
                    simd_mode,
                );
            }
        } else {
            let out_idx = tree_idx % num_outputs;
            for lr in 0..active_rows {
                let gr = global_row_start + lr;
                if gr >= earliest_err_row.load(Ordering::Relaxed) {
                    active_rows = lr;
                    break;
                }
                match eval_tree_general_leaf(tree, matrix.row(tile_row_start + lr)) {
                    Ok(leaf) => {
                        tile_out[lr * num_outputs + out_idx] += leaf.threshold_or_value;
                    }
                    Err(_) => {
                        earliest_err_row.fetch_min(gr, Ordering::Relaxed);
                        active_rows = lr;
                        break;
                    }
                }
            }
            if active_rows == 0 {
                return;
            }
        }
    }

    if active_rows == tile_rows
        && !raw_margin
        && earliest_err_row.load(Ordering::Relaxed) == usize::MAX
    {
        if num_outputs == 1 {
            apply_post_transform_scalar(post_transform, tile_out);
        } else {
            for row_slice in tile_out.chunks_exact_mut(num_outputs) {
                apply_post_transform_row(post_transform, row_slice);
            }
        }
    }
}

/// Evaluates one compile-time depth `D` [`FlatArrayTree`] across a shared-topology multi-output
/// tile (`num_outputs >= 1`) using `slot_lids` and `tree_probs`.
///
/// # Safety
/// Caller must guarantee `row_start + tile_out.len() / num_outputs <= matrix.n_rows()` and every
/// materialized slot feature in `arr.internal[1..(1 << D)]` is `< matrix.feature_cols()`.
#[allow(unsafe_code, clippy::too_many_arguments)]
#[inline(never)]
unsafe fn eval_array_tree_tile_shared_const<const D: usize, const MODE: u8, M: MatrixRows>(
    arr: &FlatArrayTree,
    slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
    tree_probs: &[f64],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
) {
    let tile_rows = tile_out.len() / num_outputs;
    let mut lr = 0usize;
    while lr + 8 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 8 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows8(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slots = unsafe { eval_array_tree_slots_8_const::<D, MODE, _>(arr, rows) };
        let lids = slots.map(|slot| slot_lids[slot]);
        acc_shared_probs_8(
            &mut tile_out[lr * num_outputs..(lr + 8) * num_outputs],
            &lids,
            tree_probs,
            num_outputs,
        );
        lr += 8;
    }
    if lr + 4 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 4 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows4(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slots = unsafe { eval_array_tree_slots_4_const::<D, MODE, _>(arr, rows) };
        for (row_out, slot) in tile_out[lr * num_outputs..(lr + 4) * num_outputs]
            .chunks_exact_mut(num_outputs)
            .zip(slots)
        {
            acc_shared_probs_1(row_out, slot_lids[slot], tree_probs, num_outputs);
        }
        lr += 4;
    }
    while lr < tile_rows {
        // SAFETY: Caller guarantees `row_start + lr < matrix.n_rows()`.
        let row = unsafe { matrix.fast_row(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slot = unsafe { eval_array_tree_slot_1_const::<D, MODE, _>(arr, row) };
        acc_shared_probs_1(
            &mut tile_out[lr * num_outputs..(lr + 1) * num_outputs],
            slot_lids[slot],
            tree_probs,
            num_outputs,
        );
        lr += 1;
    }
}

struct HybridSparseLidBuffers<'a> {
    tile_lids: &'a mut [u32; HYBRID_SUB_TILE],
    tail_rows: &'a mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &'a mut [u32; HYBRID_SUB_TILE],
}

/// Evaluates a sub-tile of `sub_len <= HYBRID_SUB_TILE` rows for a hybrid (`max_depth > 6`)
/// shared-topology tree into `tile_lids[..sub_len]`.
///
/// # Safety
/// Caller must guarantee `sub_len <= HYBRID_SUB_TILE`, `sub_row_base + sub_len <= matrix.n_rows()`,
/// `nodes` comes from a validated fast-numerical [`FlatTree`] with
/// `tree.n_features() <= matrix.feature_cols()`, and `(arr, cont_nodes, slot_lids, cont_mask)`
/// were populated from `nodes`.
#[allow(unsafe_code, clippy::too_many_arguments)]
#[inline(always)]
unsafe fn eval_hybrid_tree_subtile_lids<const MODE: u8, const TAIL_CMP: u8, M: MatrixRows>(
    arr: &FlatArrayTree,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    nodes: &[TreeNode],
    matrix: &M,
    sub_row_base: usize,
    sub_len: usize,
    tile_lids: &mut [u32; HYBRID_SUB_TILE],
    tail_rows: &mut [u16; HYBRID_SUB_TILE],
    tail_nodes: &mut [u32; HYBRID_SUB_TILE],
) {
    debug_assert!(sub_len <= HYBRID_SUB_TILE);
    const MASK: usize = HYBRID_SUB_TILE - 1;
    let mut tail_count = 0usize;

    let mut lr = 0usize;
    while lr + 8 <= sub_len {
        // SAFETY: Caller guarantees `sub_row_base + lr + 8 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows8(sub_row_base + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slots = unsafe { eval_array_tree_6_slots_8::<MODE, _>(arr, rows) };
        for lane in 0..8 {
            let slot = slots[lane];
            tile_lids[lr + lane] = slot_lids[slot];
            let is_cont = ((cont_mask >> slot) & 1) as usize;
            tail_rows[tail_count & MASK] = (lr + lane) as u16;
            tail_nodes[tail_count & MASK] = cont_nodes[slot];
            tail_count += is_cont;
        }
        lr += 8;
    }
    if lr + 4 <= sub_len {
        // SAFETY: Caller guarantees `sub_row_base + lr + 4 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows4(sub_row_base + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slots = unsafe { eval_array_tree_6_slots_4::<MODE, _>(arr, rows) };
        for lane in 0..4 {
            let slot = slots[lane];
            tile_lids[lr + lane] = slot_lids[slot];
            let is_cont = ((cont_mask >> slot) & 1) as usize;
            tail_rows[tail_count & MASK] = (lr + lane) as u16;
            tail_nodes[tail_count & MASK] = cont_nodes[slot];
            tail_count += is_cont;
        }
        lr += 4;
    }
    while lr < sub_len {
        // SAFETY: Caller guarantees `sub_row_base + lr < matrix.n_rows()`.
        let row = unsafe { matrix.fast_row(sub_row_base + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slot = unsafe { eval_array_tree_6_slot_1::<MODE, _>(arr, row) };
        tile_lids[lr] = slot_lids[slot];
        let is_cont = ((cont_mask >> slot) & 1) as usize;
        tail_rows[tail_count & MASK] = lr as u16;
        tail_nodes[tail_count & MASK] = cont_nodes[slot];
        tail_count += is_cont;
        lr += 1;
    }

    let mut ti = 0usize;
    while ti + 8 <= tail_count {
        let local_rows: [usize; 8] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
        let node_ids: [usize; 8] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
        let rows: [M::FastRow<'_>; 8] = core::array::from_fn(|k| {
            // SAFETY: Every compacted `local_rows[k] < sub_len`.
            unsafe { matrix.fast_row(sub_row_base + local_rows[k]) }
        });
        // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< nodes.len()`.
        let leaves = unsafe {
            finish_numerical_leaf_nodes_8_from_internal::<TAIL_CMP, _>(nodes, node_ids, rows)
        };
        for k in 0..8 {
            tile_lids[local_rows[k] & MASK] = leaves[k].right_child_or_leaf_id;
        }
        ti += 8;
    }
    if ti + 4 <= tail_count {
        let local_rows: [usize; 4] = core::array::from_fn(|k| tail_rows[ti + k] as usize);
        let node_ids: [usize; 4] = core::array::from_fn(|k| tail_nodes[ti + k] as usize);
        let rows: [M::FastRow<'_>; 4] = core::array::from_fn(|k| {
            // SAFETY: Every compacted `local_rows[k] < sub_len`.
            unsafe { matrix.fast_row(sub_row_base + local_rows[k]) }
        });
        // SAFETY: Every compacted `node_ids[k]` is a validated internal node `< nodes.len()`.
        let leaves = unsafe {
            finish_numerical_leaf_nodes_4_from_internal::<TAIL_CMP, _>(nodes, node_ids, rows)
        };
        for k in 0..4 {
            tile_lids[local_rows[k] & MASK] = leaves[k].right_child_or_leaf_id;
        }
        ti += 4;
    }
    while ti < tail_count {
        let r = tail_rows[ti] as usize;
        // SAFETY: `r < sub_len`, so `sub_row_base + r < matrix.n_rows()`.
        let row = unsafe { matrix.fast_row(sub_row_base + r) };
        // SAFETY: `tail_nodes[ti]` is a validated internal node `< nodes.len()`.
        let leaf = unsafe {
            finish_numerical_leaf_node_from_internal::<TAIL_CMP, _>(
                nodes,
                tail_nodes[ti] as usize,
                row,
            )
        };
        tile_lids[r & MASK] = leaf.right_child_or_leaf_id;
        ti += 1;
    }
}

#[allow(unsafe_code, clippy::too_many_arguments)]
#[inline(never)]
unsafe fn eval_hybrid_dense_tree_tile_shared<const MODE: u8, const TAIL_CMP: u8, M: MatrixRows>(
    arr: &FlatArrayTree,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    nodes: &[TreeNode],
    tree_probs: &[f64],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
) {
    let tile_rows = tile_out.len() / num_outputs;
    let mut lr = 0usize;
    while lr + 8 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 8 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows8(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slots = unsafe { eval_array_tree_6_slots_8::<MODE, _>(arr, rows) };
        let node_ids: [usize; 8] = core::array::from_fn(|k| cont_nodes[slots[k]] as usize);
        // SAFETY: Every `cont_nodes[0..64]` is a valid internal node index `< nodes.len()`.
        let leaves = unsafe {
            finish_numerical_leaf_nodes_8_from_internal::<TAIL_CMP, _>(nodes, node_ids, rows)
        };
        let lids = leaves.map(|n| n.right_child_or_leaf_id);
        acc_shared_probs_8(
            &mut tile_out[lr * num_outputs..(lr + 8) * num_outputs],
            &lids,
            tree_probs,
            num_outputs,
        );
        lr += 8;
    }
    if lr + 4 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 4 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows4(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slots = unsafe { eval_array_tree_6_slots_4::<MODE, _>(arr, rows) };
        let node_ids: [usize; 4] = core::array::from_fn(|k| cont_nodes[slots[k]] as usize);
        // SAFETY: Every `cont_nodes[0..64]` is a valid internal node index `< nodes.len()`.
        let leaves = unsafe {
            finish_numerical_leaf_nodes_4_from_internal::<TAIL_CMP, _>(nodes, node_ids, rows)
        };
        for (row_out, leaf) in tile_out[lr * num_outputs..(lr + 4) * num_outputs]
            .chunks_exact_mut(num_outputs)
            .zip(leaves)
        {
            acc_shared_probs_1(
                row_out,
                leaf.right_child_or_leaf_id,
                tree_probs,
                num_outputs,
            );
        }
        lr += 4;
    }
    while lr < tile_rows {
        // SAFETY: Caller guarantees `row_start + lr < matrix.n_rows()`.
        let row = unsafe { matrix.fast_row(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slot = unsafe { eval_array_tree_6_slot_1::<MODE, _>(arr, row) };
        // SAFETY: Every `cont_nodes[0..64]` is a valid internal node index `< nodes.len()`.
        let leaf = unsafe {
            finish_numerical_leaf_node_from_internal::<TAIL_CMP, _>(
                nodes,
                cont_nodes[slot] as usize,
                row,
            )
        };
        acc_shared_probs_1(
            &mut tile_out[lr * num_outputs..(lr + 1) * num_outputs],
            leaf.right_child_or_leaf_id,
            tree_probs,
            num_outputs,
        );
        lr += 1;
    }
}

#[allow(unsafe_code, clippy::too_many_arguments)]
#[inline(never)]
unsafe fn eval_hybrid_mostly_dense_tree_tile_shared<
    const MODE: u8,
    const TAIL_CMP: u8,
    M: MatrixRows,
>(
    arr: &FlatArrayTree,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    nodes: &[TreeNode],
    tree_probs: &[f64],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
) {
    let tile_rows = tile_out.len() / num_outputs;
    let mut lr = 0usize;
    while lr + 8 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 8 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows8(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slots = unsafe { eval_array_tree_6_slots_8::<MODE, _>(arr, rows) };
        let lids = if !any_cont_usize8(cont_mask, &slots) {
            slots.map(|slot| slot_lids[slot])
        } else {
            let node_ids: [usize; 8] = core::array::from_fn(|k| cont_nodes[slots[k]] as usize);
            // SAFETY: Every `cont_nodes[0..64]` is a validated leaf or internal node `< nodes.len()`.
            let leaves = unsafe {
                finish_numerical_leaf_nodes_8_from_idx::<TAIL_CMP, _>(nodes, node_ids, rows)
            };
            leaves.map(|n| n.right_child_or_leaf_id)
        };
        acc_shared_probs_8(
            &mut tile_out[lr * num_outputs..(lr + 8) * num_outputs],
            &lids,
            tree_probs,
            num_outputs,
        );
        lr += 8;
    }
    if lr + 4 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 4 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows4(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slots = unsafe { eval_array_tree_6_slots_4::<MODE, _>(arr, rows) };
        let node_ids: [usize; 4] = core::array::from_fn(|k| cont_nodes[slots[k]] as usize);
        // SAFETY: Every `cont_nodes[0..64]` is a validated leaf or internal node `< nodes.len()`.
        let leaves =
            unsafe { finish_numerical_leaf_nodes_4_from_idx::<TAIL_CMP, _>(nodes, node_ids, rows) };
        for (row_out, leaf) in tile_out[lr * num_outputs..(lr + 4) * num_outputs]
            .chunks_exact_mut(num_outputs)
            .zip(leaves)
        {
            acc_shared_probs_1(
                row_out,
                leaf.right_child_or_leaf_id,
                tree_probs,
                num_outputs,
            );
        }
        lr += 4;
    }
    while lr < tile_rows {
        // SAFETY: Caller guarantees `row_start + lr < matrix.n_rows()`.
        let row = unsafe { matrix.fast_row(row_start + lr) };
        // SAFETY: Caller guarantees every materialized slot feature `< matrix.feature_cols()`.
        let slot = unsafe { eval_array_tree_6_slot_1::<MODE, _>(arr, row) };
        let lid = if ((cont_mask >> slot) & 1) == 0 {
            slot_lids[slot]
        } else {
            // SAFETY: Set bit of `cont_mask` guarantees `cont_nodes[slot]` is internal `< nodes.len()`.
            let leaf = unsafe {
                finish_numerical_leaf_node_from_internal::<TAIL_CMP, _>(
                    nodes,
                    cont_nodes[slot] as usize,
                    row,
                )
            };
            leaf.right_child_or_leaf_id
        };
        acc_shared_probs_1(
            &mut tile_out[lr * num_outputs..(lr + 1) * num_outputs],
            lid,
            tree_probs,
            num_outputs,
        );
        lr += 1;
    }
}

#[allow(unsafe_code, clippy::too_many_arguments)]
#[inline(never)]
unsafe fn eval_hybrid_sparse_tree_tile_shared<const MODE: u8, const TAIL_CMP: u8, M: MatrixRows>(
    arr: &FlatArrayTree,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
    cont_mask: u64,
    nodes: &[TreeNode],
    tree_probs: &[f64],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    bufs: &mut HybridSparseLidBuffers<'_>,
) {
    let tile_rows = tile_out.len() / num_outputs;
    let mut sub_off = 0usize;
    while sub_off < tile_rows {
        let sub_len = (tile_rows - sub_off).min(HYBRID_SUB_TILE);
        // SAFETY: `row_start + sub_off + sub_len <= matrix.n_rows()` and validated tree bounds hold.
        unsafe {
            eval_hybrid_tree_subtile_lids::<MODE, TAIL_CMP, M>(
                arr,
                cont_nodes,
                slot_lids,
                cont_mask,
                nodes,
                matrix,
                row_start + sub_off,
                sub_len,
                bufs.tile_lids,
                bufs.tail_rows,
                bufs.tail_nodes,
            );
        }
        for (row_out, &lid) in tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs]
            .chunks_exact_mut(num_outputs)
            .zip(&bufs.tile_lids[..sub_len])
        {
            acc_shared_probs_1(row_out, lid, tree_probs, num_outputs);
        }
        sub_off += sub_len;
    }
}

#[allow(unsafe_code)]
#[inline(never)]
unsafe fn eval_pointer_tree_tile_shared<const CMP: u8, M: MatrixRows>(
    nodes: &[TreeNode],
    tree_probs: &[f64],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
) {
    let tile_rows = tile_out.len() / num_outputs;
    let mut lr = 0usize;
    while lr + 8 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 8 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows8(row_start + lr) };
        // SAFETY: Caller guarantees validated `nodes` and feature bounds.
        let leaves = unsafe { eval_tree_numerical_leaf_nodes_8::<CMP, _>(nodes, rows) };
        let lids = leaves.map(|n| n.right_child_or_leaf_id);
        acc_shared_probs_8(
            &mut tile_out[lr * num_outputs..(lr + 8) * num_outputs],
            &lids,
            tree_probs,
            num_outputs,
        );
        lr += 8;
    }
    if lr + 4 <= tile_rows {
        // SAFETY: Caller guarantees `row_start + lr + 4 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows4(row_start + lr) };
        // SAFETY: Caller guarantees validated `nodes` and feature bounds.
        let leaves = unsafe { eval_tree_numerical_leaf_nodes_4::<CMP, _>(nodes, rows) };
        for (row_out, leaf) in tile_out[lr * num_outputs..(lr + 4) * num_outputs]
            .chunks_exact_mut(num_outputs)
            .zip(leaves)
        {
            acc_shared_probs_1(
                row_out,
                leaf.right_child_or_leaf_id,
                tree_probs,
                num_outputs,
            );
        }
        lr += 4;
    }
    while lr < tile_rows {
        // SAFETY: Caller guarantees `row_start + lr < matrix.n_rows()`.
        let row = unsafe { matrix.fast_row(row_start + lr) };
        // SAFETY: Caller guarantees validated `nodes` (`nodes.len() >= 1`) and feature bounds.
        let leaf =
            unsafe { finish_numerical_leaf_node_from_idx_unchecked::<CMP, _>(nodes, 0, row) };
        acc_shared_probs_1(
            &mut tile_out[lr * num_outputs..(lr + 1) * num_outputs],
            leaf.right_child_or_leaf_id,
            tree_probs,
            num_outputs,
        );
        lr += 1;
    }
}

#[allow(unsafe_code)]
#[inline(always)]
unsafe fn eval_pointer_tree_tile_shared_auto<M: MatrixRows>(
    tree: &FlatTree,
    tree_probs: &[f64],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
) {
    let nodes = tree.nodes();
    match tree_num_cmp_mode(tree) {
        NUM_CMP_LE => {
            // SAFETY: Caller guarantees row/feature/table bounds and `tree` is fast-numerical.
            unsafe {
                eval_pointer_tree_tile_shared::<NUM_CMP_LE, M>(
                    nodes,
                    tree_probs,
                    matrix,
                    row_start,
                    tile_out,
                    num_outputs,
                );
            }
        }
        NUM_CMP_LT => {
            // SAFETY: Caller guarantees row/feature/table bounds and `tree` is fast-numerical.
            unsafe {
                eval_pointer_tree_tile_shared::<NUM_CMP_LT, M>(
                    nodes,
                    tree_probs,
                    matrix,
                    row_start,
                    tile_out,
                    num_outputs,
                );
            }
        }
        _ => {
            // SAFETY: Caller guarantees row/feature/table bounds and `tree` is fast-numerical.
            unsafe {
                eval_pointer_tree_tile_shared::<NUM_CMP_MIXED, M>(
                    nodes,
                    tree_probs,
                    matrix,
                    row_start,
                    tile_out,
                    num_outputs,
                );
            }
        }
    }
}

type ArraySharedFn<M> =
    unsafe fn(&FlatArrayTree, &[u32; ARRAY_TREE_MAX_LEAVES], &[f64], &M, usize, &mut [f64], usize);
type HybridDenseSharedFn<M> = unsafe fn(
    &FlatArrayTree,
    &[u32; ARRAY_TREE_MAX_LEAVES],
    &[TreeNode],
    &[f64],
    &M,
    usize,
    &mut [f64],
    usize,
);
type HybridMostlyDenseSharedFn<M> = unsafe fn(
    &FlatArrayTree,
    &[u32; ARRAY_TREE_MAX_LEAVES],
    &[u32; ARRAY_TREE_MAX_LEAVES],
    u64,
    &[TreeNode],
    &[f64],
    &M,
    usize,
    &mut [f64],
    usize,
);
type HybridSparseSharedFn<M> = unsafe fn(
    &FlatArrayTree,
    &[u32; ARRAY_TREE_MAX_LEAVES],
    &[u32; ARRAY_TREE_MAX_LEAVES],
    u64,
    &[TreeNode],
    &[f64],
    &M,
    usize,
    &mut [f64],
    usize,
    &mut HybridSparseLidBuffers<'_>,
);

#[allow(unsafe_code, clippy::too_many_arguments)]
#[inline]
unsafe fn eval_loaded_general_tree_shared<M: MatrixRows>(
    arr: &FlatArrayTree,
    cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES],
    slot_lids: &[u32; ARRAY_TREE_MAX_LEAVES],
    depth_tag: u8,
    mode: u8,
    cont_mask: u64,
    nodes: &[TreeNode],
    tree_probs: &[f64],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    bufs: &mut HybridSparseLidBuffers<'_>,
) {
    if (depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
        let eval_fn: ArraySharedFn<M> = match (depth_tag, mode) {
            (1, ARRAY_MODE_LE_DEF_LEFT) => {
                eval_array_tree_tile_shared_const::<1, ARRAY_MODE_LE_DEF_LEFT, M>
            }
            (1, ARRAY_MODE_LE_MIXED_DEF) => {
                eval_array_tree_tile_shared_const::<1, ARRAY_MODE_LE_MIXED_DEF, M>
            }
            (1, ARRAY_MODE_LT_DEF_LEFT) => {
                eval_array_tree_tile_shared_const::<1, ARRAY_MODE_LT_DEF_LEFT, M>
            }
            (1, ARRAY_MODE_LT_MIXED_DEF) => {
                eval_array_tree_tile_shared_const::<1, ARRAY_MODE_LT_MIXED_DEF, M>
            }
            (1, _) => eval_array_tree_tile_shared_const::<1, ARRAY_MODE_MIXED, M>,
            (2, ARRAY_MODE_LE_DEF_LEFT) => {
                eval_array_tree_tile_shared_const::<2, ARRAY_MODE_LE_DEF_LEFT, M>
            }
            (2, ARRAY_MODE_LE_MIXED_DEF) => {
                eval_array_tree_tile_shared_const::<2, ARRAY_MODE_LE_MIXED_DEF, M>
            }
            (2, ARRAY_MODE_LT_DEF_LEFT) => {
                eval_array_tree_tile_shared_const::<2, ARRAY_MODE_LT_DEF_LEFT, M>
            }
            (2, ARRAY_MODE_LT_MIXED_DEF) => {
                eval_array_tree_tile_shared_const::<2, ARRAY_MODE_LT_MIXED_DEF, M>
            }
            (2, _) => eval_array_tree_tile_shared_const::<2, ARRAY_MODE_MIXED, M>,
            (3, ARRAY_MODE_LE_DEF_LEFT) => {
                eval_array_tree_tile_shared_const::<3, ARRAY_MODE_LE_DEF_LEFT, M>
            }
            (3, ARRAY_MODE_LE_MIXED_DEF) => {
                eval_array_tree_tile_shared_const::<3, ARRAY_MODE_LE_MIXED_DEF, M>
            }
            (3, ARRAY_MODE_LT_DEF_LEFT) => {
                eval_array_tree_tile_shared_const::<3, ARRAY_MODE_LT_DEF_LEFT, M>
            }
            (3, ARRAY_MODE_LT_MIXED_DEF) => {
                eval_array_tree_tile_shared_const::<3, ARRAY_MODE_LT_MIXED_DEF, M>
            }
            (3, _) => eval_array_tree_tile_shared_const::<3, ARRAY_MODE_MIXED, M>,
            (4, ARRAY_MODE_LE_DEF_LEFT) => {
                eval_array_tree_tile_shared_const::<4, ARRAY_MODE_LE_DEF_LEFT, M>
            }
            (4, ARRAY_MODE_LE_MIXED_DEF) => {
                eval_array_tree_tile_shared_const::<4, ARRAY_MODE_LE_MIXED_DEF, M>
            }
            (4, ARRAY_MODE_LT_DEF_LEFT) => {
                eval_array_tree_tile_shared_const::<4, ARRAY_MODE_LT_DEF_LEFT, M>
            }
            (4, ARRAY_MODE_LT_MIXED_DEF) => {
                eval_array_tree_tile_shared_const::<4, ARRAY_MODE_LT_MIXED_DEF, M>
            }
            (4, _) => eval_array_tree_tile_shared_const::<4, ARRAY_MODE_MIXED, M>,
            (5, ARRAY_MODE_LE_DEF_LEFT) => {
                eval_array_tree_tile_shared_const::<5, ARRAY_MODE_LE_DEF_LEFT, M>
            }
            (5, ARRAY_MODE_LE_MIXED_DEF) => {
                eval_array_tree_tile_shared_const::<5, ARRAY_MODE_LE_MIXED_DEF, M>
            }
            (5, ARRAY_MODE_LT_DEF_LEFT) => {
                eval_array_tree_tile_shared_const::<5, ARRAY_MODE_LT_DEF_LEFT, M>
            }
            (5, ARRAY_MODE_LT_MIXED_DEF) => {
                eval_array_tree_tile_shared_const::<5, ARRAY_MODE_LT_MIXED_DEF, M>
            }
            (5, _) => eval_array_tree_tile_shared_const::<5, ARRAY_MODE_MIXED, M>,
            (_, ARRAY_MODE_LE_DEF_LEFT) => {
                eval_array_tree_tile_shared_const::<6, ARRAY_MODE_LE_DEF_LEFT, M>
            }
            (_, ARRAY_MODE_LE_MIXED_DEF) => {
                eval_array_tree_tile_shared_const::<6, ARRAY_MODE_LE_MIXED_DEF, M>
            }
            (_, ARRAY_MODE_LT_DEF_LEFT) => {
                eval_array_tree_tile_shared_const::<6, ARRAY_MODE_LT_DEF_LEFT, M>
            }
            (_, ARRAY_MODE_LT_MIXED_DEF) => {
                eval_array_tree_tile_shared_const::<6, ARRAY_MODE_LT_MIXED_DEF, M>
            }
            (_, _) => eval_array_tree_tile_shared_const::<6, ARRAY_MODE_MIXED, M>,
        };
        // SAFETY: Caller guarantees row/feature/table bounds and validated `(arr, slot_lids)`.
        unsafe {
            eval_fn(
                arr,
                slot_lids,
                tree_probs,
                matrix,
                row_start,
                tile_out,
                num_outputs,
            )
        };
    } else if cont_mask == u64::MAX {
        let eval_fn: HybridDenseSharedFn<M> = match mode {
            ARRAY_MODE_LE_DEF_LEFT => {
                eval_hybrid_dense_tree_tile_shared::<ARRAY_MODE_LE_DEF_LEFT, NUM_CMP_LE, M>
            }
            ARRAY_MODE_LE_MIXED_DEF => {
                eval_hybrid_dense_tree_tile_shared::<ARRAY_MODE_LE_MIXED_DEF, NUM_CMP_LE, M>
            }
            ARRAY_MODE_LT_DEF_LEFT => {
                eval_hybrid_dense_tree_tile_shared::<ARRAY_MODE_LT_DEF_LEFT, NUM_CMP_LT, M>
            }
            ARRAY_MODE_LT_MIXED_DEF => {
                eval_hybrid_dense_tree_tile_shared::<ARRAY_MODE_LT_MIXED_DEF, NUM_CMP_LT, M>
            }
            _ => eval_hybrid_dense_tree_tile_shared::<ARRAY_MODE_MIXED, NUM_CMP_MIXED, M>,
        };
        // SAFETY: Caller guarantees row/feature/table bounds and `cont_mask == u64::MAX`.
        unsafe {
            eval_fn(
                arr,
                cont_nodes,
                nodes,
                tree_probs,
                matrix,
                row_start,
                tile_out,
                num_outputs,
            );
        }
    } else if cont_mask.count_ones() >= HYBRID_DENSE_FRONTIER_MIN_SLOTS {
        let eval_fn: HybridMostlyDenseSharedFn<M> = match mode {
            ARRAY_MODE_LE_DEF_LEFT => {
                eval_hybrid_mostly_dense_tree_tile_shared::<ARRAY_MODE_LE_DEF_LEFT, NUM_CMP_LE, M>
            }
            ARRAY_MODE_LE_MIXED_DEF => {
                eval_hybrid_mostly_dense_tree_tile_shared::<ARRAY_MODE_LE_MIXED_DEF, NUM_CMP_LE, M>
            }
            ARRAY_MODE_LT_DEF_LEFT => {
                eval_hybrid_mostly_dense_tree_tile_shared::<ARRAY_MODE_LT_DEF_LEFT, NUM_CMP_LT, M>
            }
            ARRAY_MODE_LT_MIXED_DEF => {
                eval_hybrid_mostly_dense_tree_tile_shared::<ARRAY_MODE_LT_MIXED_DEF, NUM_CMP_LT, M>
            }
            _ => eval_hybrid_mostly_dense_tree_tile_shared::<ARRAY_MODE_MIXED, NUM_CMP_MIXED, M>,
        };
        // SAFETY: Caller guarantees row/feature/table bounds and validated `(arr, cont_nodes, slot_lids)`.
        unsafe {
            eval_fn(
                arr,
                cont_nodes,
                slot_lids,
                cont_mask,
                nodes,
                tree_probs,
                matrix,
                row_start,
                tile_out,
                num_outputs,
            );
        }
    } else {
        let eval_fn: HybridSparseSharedFn<M> = match mode {
            ARRAY_MODE_LE_DEF_LEFT => {
                eval_hybrid_sparse_tree_tile_shared::<ARRAY_MODE_LE_DEF_LEFT, NUM_CMP_LE, M>
            }
            ARRAY_MODE_LE_MIXED_DEF => {
                eval_hybrid_sparse_tree_tile_shared::<ARRAY_MODE_LE_MIXED_DEF, NUM_CMP_LE, M>
            }
            ARRAY_MODE_LT_DEF_LEFT => {
                eval_hybrid_sparse_tree_tile_shared::<ARRAY_MODE_LT_DEF_LEFT, NUM_CMP_LT, M>
            }
            ARRAY_MODE_LT_MIXED_DEF => {
                eval_hybrid_sparse_tree_tile_shared::<ARRAY_MODE_LT_MIXED_DEF, NUM_CMP_LT, M>
            }
            _ => eval_hybrid_sparse_tree_tile_shared::<ARRAY_MODE_MIXED, NUM_CMP_MIXED, M>,
        };
        // SAFETY: Caller guarantees row/feature/table bounds and validated `(arr, cont_nodes, slot_lids)`.
        unsafe {
            eval_fn(
                arr,
                cont_nodes,
                slot_lids,
                cont_mask,
                nodes,
                tree_probs,
                matrix,
                row_start,
                tile_out,
                num_outputs,
                bufs,
            );
        }
    }
}

#[allow(unsafe_code, clippy::too_many_arguments)]
#[inline]
fn eval_numerical_tree_tile_shared<M: MatrixRows>(
    tree: &FlatTree,
    tree_probs: &[f64],
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    scratch: &mut ArrayTreeScratch,
    simd_mode: PredictSimdMode,
) {
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 {
        return;
    }
    let nodes = tree.nodes();
    let max_depth = tree.max_depth();

    if max_depth == 0 {
        let lid = nodes[0].right_child_or_leaf_id;
        for row_out in tile_out.chunks_exact_mut(num_outputs) {
            acc_shared_probs_1(row_out, lid, tree_probs, num_outputs);
        }
        return;
    }

    assert!(
        row_start
            .checked_add(tile_rows)
            .is_some_and(|end| end <= matrix.n_rows())
            && tree.n_features() <= matrix.feature_cols(),
        "validated numerical shared tile bounds violated"
    );

    let simd_lanes = simd_mode.simd_f32_lanes(matrix);
    if tile_rows >= flat_tree_min_simd_tile_rows(max_depth, tree.num_leaves(), simd_lanes) {
        let cmp_mode = tree_num_cmp_mode(tree);
        #[cfg(target_arch = "x86_64")]
        if let Some((data, n_cols)) = matrix.row_major_f32() {
            if simd_mode.has_avx512() && n_cols <= predict_avx512::AVX512_MAX_GATHER_COLS {
                if max_depth <= ARRAY_TREE_MAX_DEPTH as u32 {
                    predict_avx512::dispatch_shared(
                        scratch,
                        nodes,
                        max_depth as usize,
                        tree_probs,
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                        num_outputs,
                    );
                } else {
                    predict_avx512::dispatch_hybrid_shared(
                        scratch,
                        nodes,
                        cmp_mode,
                        tree_probs,
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                        num_outputs,
                    );
                }
                return;
            }
            if simd_mode.has_avx2() && n_cols <= (i32::MAX as usize) / 8 {
                if max_depth <= ARRAY_TREE_MAX_DEPTH as u32 {
                    avx2_array_f32::dispatch_shared(
                        scratch,
                        nodes,
                        max_depth as usize,
                        tree_probs,
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                        num_outputs,
                    );
                } else {
                    avx2_array_f32::dispatch_hybrid_shared(
                        scratch,
                        nodes,
                        cmp_mode,
                        tree_probs,
                        data,
                        n_cols,
                        row_start,
                        tile_out,
                        num_outputs,
                    );
                }
                return;
            }
        }

        let (depth_tag, cont_mask, any_default_right) = if max_depth <= ARRAY_TREE_MAX_DEPTH as u32
        {
            let any_dr = scratch.load_from_flat_tree(nodes, max_depth as usize);
            populate_slot_leaf_ids_complete(
                nodes,
                max_depth as usize,
                &scratch.src_nodes,
                &mut scratch.slot_lids,
            );
            (max_depth as u8, 0, any_dr)
        } else {
            let (cm, any_dr) = scratch.load_from_flat_tree_hybrid(nodes);
            let cont_slice: &[u32; ARRAY_TREE_MAX_LEAVES] = scratch.src_nodes
                [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES]
                .try_into()
                .expect("depth-6 continuation slice has exact length ARRAY_TREE_MAX_LEAVES");
            populate_slot_leaf_ids_hybrid(nodes, cm, cont_slice, &mut scratch.slot_lids);
            ((ARRAY_TREE_MAX_DEPTH + 1) as u8, cm, any_dr)
        };
        let mode = select_array_mode(cmp_mode, any_default_right);
        let cont_nodes: &[u32; ARRAY_TREE_MAX_LEAVES] = scratch.src_nodes
            [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES]
            .try_into()
            .expect("depth-6 continuation slice has exact length ARRAY_TREE_MAX_LEAVES");
        let mut bufs = HybridSparseLidBuffers {
            tile_lids: &mut scratch.tile_lids,
            tail_rows: &mut scratch.tail_rows,
            tail_nodes: &mut scratch.tail_nodes,
        };
        // SAFETY: Upfront `assert!` proves row/feature bounds and `scratch` was populated from
        // validated `nodes`.
        unsafe {
            eval_loaded_general_tree_shared(
                &scratch.tree,
                cont_nodes,
                &scratch.slot_lids,
                depth_tag,
                mode,
                cont_mask,
                nodes,
                tree_probs,
                matrix,
                row_start,
                tile_out,
                num_outputs,
                &mut bufs,
            );
        }
        return;
    }

    // SAFETY: Upfront `assert!` proves row/feature bounds and `tree` is validated fast-numerical.
    unsafe {
        eval_pointer_tree_tile_shared_auto(
            tree,
            tree_probs,
            matrix,
            row_start,
            tile_out,
            num_outputs,
        );
    }
}

#[inline]
fn any_shared_tree_uses_array_scratch(
    trees: &[FlatTree],
    n_logical_trees: usize,
    stride: usize,
    tile_rows: usize,
    simd_f32_lanes: usize,
) -> bool {
    if tile_rows < ARRAY_TREE_MIN_TILE_ROWS {
        return false;
    }
    if tile_rows >= ARRAY_TREE_MAX_MIN_TILE_ROWS {
        return (0..n_logical_trees).any(|t| trees[t * stride].max_depth() > 0);
    }
    (0..n_logical_trees).any(|t| {
        let tree = &trees[t * stride];
        let d = tree.max_depth();
        d > 0 && tile_rows >= flat_tree_min_simd_tile_rows(d, tree.num_leaves(), simd_f32_lanes)
    })
}

#[inline(always)]
fn shared_tree_probs<'a>(
    tree: &FlatTree,
    leaf_vectors: &'a [f64],
    offset: usize,
    num_outputs: usize,
) -> &'a [f64] {
    let len = (tree.num_leaves() as usize) * num_outputs;
    &leaf_vectors[offset..offset + len]
}

#[allow(unsafe_code, clippy::too_many_arguments)]
fn eval_tile_shared_numerical_pointer_only<M: MatrixRows>(
    trees: &[FlatTree],
    n_logical_trees: usize,
    leaf_vectors: &[f64],
    tree_vector_offsets: &[usize],
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
) {
    let num_outputs = base_scores.len();
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 {
        return;
    }
    for row_slice in tile_out.chunks_exact_mut(num_outputs) {
        row_slice.copy_from_slice(base_scores);
    }

    assert!(
        row_start
            .checked_add(tile_rows)
            .is_some_and(|end| end <= matrix.n_rows()),
        "validated numerical shared tile row bounds violated"
    );

    for t in 0..n_logical_trees {
        let tree = &trees[t * num_outputs];
        let tree_probs = shared_tree_probs(tree, leaf_vectors, tree_vector_offsets[t], num_outputs);
        if tree.max_depth() == 0 {
            let lid = tree.nodes()[0].right_child_or_leaf_id;
            for row_out in tile_out.chunks_exact_mut(num_outputs) {
                acc_shared_probs_1(row_out, lid, tree_probs, num_outputs);
            }
        } else {
            assert!(
                tree.n_features() <= matrix.feature_cols(),
                "validated numerical shared tile feature bounds violated"
            );
            // SAFETY: Upfront `assert!`s prove row/feature bounds and `tree` is fast-numerical.
            unsafe {
                eval_pointer_tree_tile_shared_auto(
                    tree,
                    tree_probs,
                    matrix,
                    row_start,
                    tile_out,
                    num_outputs,
                );
            }
        }
    }

    if !raw_margin {
        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
            apply_post_transform_row(post_transform, row_slice);
        }
    }
}

#[allow(unsafe_code, clippy::too_many_arguments)]
fn eval_tile_shared_numerical<M: MatrixRows>(
    trees: &[FlatTree],
    n_logical_trees: usize,
    leaf_vectors: &[f64],
    tree_vector_offsets: &[usize],
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    scratch: &mut ArrayTreeScratch,
    simd_mode: PredictSimdMode,
) {
    let num_outputs = base_scores.len();
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if n_logical_trees >= 2
        && let Some((data, n_cols)) = matrix.row_major_f32()
        && tile_rows >= ARRAY_TREE_MAX_MIN_TILE_ROWS
        && simd_mode.has_avx512()
        && n_cols <= predict_avx512::AVX512_MAX_GATHER_COLS
    {
        predict_avx512::eval_tile_shared_avx512(
            trees,
            n_logical_trees,
            leaf_vectors,
            tree_vector_offsets,
            base_scores,
            post_transform,
            raw_margin,
            data,
            n_cols,
            row_start,
            tile_out,
            scratch,
        );
        return;
    }

    for row_slice in tile_out.chunks_exact_mut(num_outputs) {
        row_slice.copy_from_slice(base_scores);
    }

    #[cfg(target_arch = "x86_64")]
    if n_logical_trees >= 2
        && let Some((data, n_cols)) = matrix.row_major_f32()
        && n_cols <= (i32::MAX as usize) / 8
        && tile_rows > avx2_f32_l1d_sub_tile(n_cols, num_outputs)
        && tile_rows >= ARRAY_TREE_MAX_MIN_TILE_ROWS
        && simd_mode.has_avx2()
    {
        let sub_tile = avx2_f32_l1d_sub_tile(n_cols, num_outputs);
        assert!(
            row_start
                .checked_add(tile_rows)
                .is_some_and(|end| end <= matrix.n_rows()),
            "validated numerical shared tile row bounds violated"
        );
        let mut batch_trees = [const { FlatArrayTreeF32::empty() }; AVX2_F32_TREE_BATCH];
        let mut batch_cont = [[0u32; ARRAY_TREE_MAX_LEAVES]; AVX2_F32_TREE_BATCH];
        let mut batch_lids = [[0u32; ARRAY_TREE_MAX_LEAVES]; AVX2_F32_TREE_BATCH];
        let mut batch_meta = [Avx2BatchTreeMeta::EMPTY; AVX2_F32_TREE_BATCH];
        let mut t_idx = 0usize;
        while t_idx < n_logical_trees {
            let lead_tree = &trees[t_idx * num_outputs];
            if lead_tree.max_depth() >= 1 {
                let mut batch_len = 0usize;
                let mut batch_bytes = 0usize;
                while batch_len < AVX2_F32_TREE_BATCH && t_idx + batch_len < n_logical_trees {
                    let logical_t = t_idx + batch_len;
                    let tree = &trees[logical_t * num_outputs];
                    let d = tree.max_depth();
                    if d == 0 {
                        break;
                    }
                    let prob_bytes = (tree.num_leaves() as usize)
                        .saturating_mul(num_outputs)
                        .saturating_mul(core::mem::size_of::<f64>());
                    let next_bytes = tree_batch_active_bytes(
                        tree,
                        core::mem::size_of::<FlatArrayTreeF32>(),
                        prob_bytes,
                    );
                    if batch_len > 0
                        && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                    {
                        break;
                    }
                    assert!(
                        tree.n_features() <= n_cols,
                        "validated numerical shared tile feature bounds violated"
                    );
                    if d <= ARRAY_TREE_MAX_DEPTH as u32 {
                        let any_dr = batch_trees[batch_len].load_from_flat_tree(
                            tree.nodes(),
                            d as usize,
                            &mut scratch.src_nodes,
                        );
                        populate_slot_leaf_ids_complete(
                            tree.nodes(),
                            d as usize,
                            &scratch.src_nodes,
                            &mut batch_lids[batch_len],
                        );
                        batch_meta[batch_len] = Avx2BatchTreeMeta {
                            tree_idx: logical_t,
                            depth_tag: d as u8,
                            any_default_right: any_dr,
                            tail_cmp_mode: 0,
                            cont_mask: 0,
                        };
                    } else {
                        let (cont_mask, any_dr) = batch_trees[batch_len]
                            .load_from_flat_tree_hybrid(tree.nodes(), &mut scratch.src_nodes);
                        batch_cont[batch_len].copy_from_slice(
                            &scratch.src_nodes
                                [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES],
                        );
                        populate_slot_leaf_ids_hybrid(
                            tree.nodes(),
                            cont_mask,
                            &batch_cont[batch_len],
                            &mut batch_lids[batch_len],
                        );
                        batch_meta[batch_len] = Avx2BatchTreeMeta {
                            tree_idx: logical_t,
                            depth_tag: (ARRAY_TREE_MAX_DEPTH + 1) as u8,
                            any_default_right: any_dr,
                            tail_cmp_mode: tree_num_cmp_mode(tree),
                            cont_mask,
                        };
                    }
                    batch_bytes = batch_bytes.saturating_add(next_bytes);
                    batch_len += 1;
                }
                if batch_len == 1 {
                    let meta = batch_meta[0];
                    let tree = &trees[meta.tree_idx * num_outputs];
                    let tree_probs = shared_tree_probs(
                        tree,
                        leaf_vectors,
                        tree_vector_offsets[meta.tree_idx],
                        num_outputs,
                    );
                    if (meta.depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
                        avx2_array_f32::eval_loaded_shared(
                            &batch_trees[0],
                            &batch_lids[0],
                            meta.depth_tag as usize,
                            meta.any_default_right,
                            tree_probs,
                            data,
                            n_cols,
                            row_start,
                            tile_out,
                            num_outputs,
                        );
                    } else {
                        avx2_array_f32::eval_loaded_hybrid_shared(
                            &batch_trees[0],
                            &batch_cont[0],
                            &batch_lids[0],
                            meta.cont_mask,
                            meta.any_default_right,
                            meta.tail_cmp_mode,
                            tree.nodes(),
                            tree_probs,
                            data,
                            n_cols,
                            row_start,
                            tile_out,
                            num_outputs,
                            &mut scratch.tile_lids,
                            &mut scratch.tail_rows,
                            &mut scratch.tail_nodes,
                        );
                    }
                } else {
                    let mut sub_off = 0usize;
                    while sub_off < tile_rows {
                        let sub_len = (tile_rows - sub_off).min(sub_tile);
                        let sub_out =
                            &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                        for b in 0..batch_len {
                            let meta = batch_meta[b];
                            let tree = &trees[meta.tree_idx * num_outputs];
                            let tree_probs = shared_tree_probs(
                                tree,
                                leaf_vectors,
                                tree_vector_offsets[meta.tree_idx],
                                num_outputs,
                            );
                            if (meta.depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
                                avx2_array_f32::eval_loaded_shared(
                                    &batch_trees[b],
                                    &batch_lids[b],
                                    meta.depth_tag as usize,
                                    meta.any_default_right,
                                    tree_probs,
                                    data,
                                    n_cols,
                                    row_start + sub_off,
                                    sub_out,
                                    num_outputs,
                                );
                            } else {
                                avx2_array_f32::eval_loaded_hybrid_shared(
                                    &batch_trees[b],
                                    &batch_cont[b],
                                    &batch_lids[b],
                                    meta.cont_mask,
                                    meta.any_default_right,
                                    meta.tail_cmp_mode,
                                    tree.nodes(),
                                    tree_probs,
                                    data,
                                    n_cols,
                                    row_start + sub_off,
                                    sub_out,
                                    num_outputs,
                                    &mut scratch.tile_lids,
                                    &mut scratch.tail_rows,
                                    &mut scratch.tail_nodes,
                                );
                            }
                        }
                        sub_off += sub_len;
                    }
                }
                t_idx += batch_len;
            } else {
                let lid = lead_tree.nodes()[0].right_child_or_leaf_id;
                let tree_probs = shared_tree_probs(
                    lead_tree,
                    leaf_vectors,
                    tree_vector_offsets[t_idx],
                    num_outputs,
                );
                for row_out in tile_out.chunks_exact_mut(num_outputs) {
                    acc_shared_probs_1(row_out, lid, tree_probs, num_outputs);
                }
                t_idx += 1;
            }
        }
        if !raw_margin {
            for row_slice in tile_out.chunks_exact_mut(num_outputs) {
                apply_post_transform_row(post_transform, row_slice);
            }
        }
        return;
    }

    let gen_sub_tile = general_l1d_sub_tile(matrix.feature_cols(), num_outputs);
    if n_logical_trees >= 2 && tile_rows > gen_sub_tile && tile_rows >= ARRAY_TREE_MAX_MIN_TILE_ROWS
    {
        assert!(
            row_start
                .checked_add(tile_rows)
                .is_some_and(|end| end <= matrix.n_rows()),
            "validated numerical shared tile row bounds violated"
        );
        let mut batch_trees = [const { FlatArrayTree::empty() }; GENERAL_TREE_BATCH];
        let mut batch_cont = [[0u32; ARRAY_TREE_MAX_LEAVES]; GENERAL_TREE_BATCH];
        let mut batch_lids = [[0u32; ARRAY_TREE_MAX_LEAVES]; GENERAL_TREE_BATCH];
        let mut batch_meta = [GeneralBatchTreeMeta::EMPTY; GENERAL_TREE_BATCH];
        let mut t_idx = 0usize;
        while t_idx < n_logical_trees {
            let lead_tree = &trees[t_idx * num_outputs];
            if lead_tree.max_depth() >= 1 {
                let mut batch_len = 0usize;
                let mut batch_bytes = 0usize;
                while batch_len < GENERAL_TREE_BATCH && t_idx + batch_len < n_logical_trees {
                    let logical_t = t_idx + batch_len;
                    let tree = &trees[logical_t * num_outputs];
                    let d = tree.max_depth();
                    if d == 0 {
                        break;
                    }
                    let prob_bytes = (tree.num_leaves() as usize)
                        .saturating_mul(num_outputs)
                        .saturating_mul(core::mem::size_of::<f64>());
                    let next_bytes = tree_batch_active_bytes(
                        tree,
                        core::mem::size_of::<FlatArrayTree>(),
                        prob_bytes,
                    );
                    if batch_len > 0
                        && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                    {
                        break;
                    }
                    assert!(
                        tree.n_features() <= matrix.feature_cols(),
                        "validated numerical shared tile feature bounds violated"
                    );
                    let cmp_mode = tree_num_cmp_mode(tree);
                    let (depth_tag, cont_mask, any_dr) = if d <= ARRAY_TREE_MAX_DEPTH as u32 {
                        let any_dr = batch_trees[batch_len].load_from_flat_tree(
                            tree.nodes(),
                            d as usize,
                            &mut scratch.src_nodes,
                        );
                        populate_slot_leaf_ids_complete(
                            tree.nodes(),
                            d as usize,
                            &scratch.src_nodes,
                            &mut batch_lids[batch_len],
                        );
                        (d as u8, 0, any_dr)
                    } else {
                        let (cm, any_dr) = batch_trees[batch_len]
                            .load_from_flat_tree_hybrid(tree.nodes(), &mut scratch.src_nodes);
                        batch_cont[batch_len].copy_from_slice(
                            &scratch.src_nodes
                                [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES],
                        );
                        populate_slot_leaf_ids_hybrid(
                            tree.nodes(),
                            cm,
                            &batch_cont[batch_len],
                            &mut batch_lids[batch_len],
                        );
                        ((ARRAY_TREE_MAX_DEPTH + 1) as u8, cm, any_dr)
                    };
                    batch_meta[batch_len] = GeneralBatchTreeMeta {
                        tree_idx: logical_t,
                        depth_tag,
                        mode: select_array_mode(cmp_mode, any_dr),
                        cont_mask,
                    };
                    batch_bytes = batch_bytes.saturating_add(next_bytes);
                    batch_len += 1;
                }
                let mut bufs = HybridSparseLidBuffers {
                    tile_lids: &mut scratch.tile_lids,
                    tail_rows: &mut scratch.tail_rows,
                    tail_nodes: &mut scratch.tail_nodes,
                };
                if batch_len == 1 {
                    let meta = batch_meta[0];
                    let tree = &trees[meta.tree_idx * num_outputs];
                    let tree_probs = shared_tree_probs(
                        tree,
                        leaf_vectors,
                        tree_vector_offsets[meta.tree_idx],
                        num_outputs,
                    );
                    // SAFETY: Upfront `assert!`s prove row/feature/table bounds across `tile_rows`
                    // and `batch_trees[0]` / `batch_cont[0]` / `batch_lids[0]` were populated from `tree`.
                    unsafe {
                        eval_loaded_general_tree_shared(
                            &batch_trees[0],
                            &batch_cont[0],
                            &batch_lids[0],
                            meta.depth_tag,
                            meta.mode,
                            meta.cont_mask,
                            tree.nodes(),
                            tree_probs,
                            matrix,
                            row_start,
                            tile_out,
                            num_outputs,
                            &mut bufs,
                        );
                    }
                } else {
                    let mut sub_off = 0usize;
                    while sub_off < tile_rows {
                        let sub_len = (tile_rows - sub_off).min(gen_sub_tile);
                        let sub_out =
                            &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                        for b in 0..batch_len {
                            let meta = batch_meta[b];
                            let tree = &trees[meta.tree_idx * num_outputs];
                            let tree_probs = shared_tree_probs(
                                tree,
                                leaf_vectors,
                                tree_vector_offsets[meta.tree_idx],
                                num_outputs,
                            );
                            // SAFETY: Upfront `assert!`s prove row/feature/table bounds across `tile_rows`
                            // and `batch_trees[b]` / `batch_cont[b]` / `batch_lids[b]` were populated from `tree`.
                            unsafe {
                                eval_loaded_general_tree_shared(
                                    &batch_trees[b],
                                    &batch_cont[b],
                                    &batch_lids[b],
                                    meta.depth_tag,
                                    meta.mode,
                                    meta.cont_mask,
                                    tree.nodes(),
                                    tree_probs,
                                    matrix,
                                    row_start + sub_off,
                                    sub_out,
                                    num_outputs,
                                    &mut bufs,
                                );
                            }
                        }
                        sub_off += sub_len;
                    }
                }
                t_idx += batch_len;
            } else {
                let lid = lead_tree.nodes()[0].right_child_or_leaf_id;
                let tree_probs = shared_tree_probs(
                    lead_tree,
                    leaf_vectors,
                    tree_vector_offsets[t_idx],
                    num_outputs,
                );
                for row_out in tile_out.chunks_exact_mut(num_outputs) {
                    acc_shared_probs_1(row_out, lid, tree_probs, num_outputs);
                }
                t_idx += 1;
            }
        }
        if !raw_margin {
            for row_slice in tile_out.chunks_exact_mut(num_outputs) {
                apply_post_transform_row(post_transform, row_slice);
            }
        }
        return;
    }

    for t in 0..n_logical_trees {
        let tree = &trees[t * num_outputs];
        let tree_probs = shared_tree_probs(tree, leaf_vectors, tree_vector_offsets[t], num_outputs);
        eval_numerical_tree_tile_shared(
            tree,
            tree_probs,
            matrix,
            row_start,
            tile_out,
            num_outputs,
            scratch,
            simd_mode,
        );
    }

    if !raw_margin {
        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
            apply_post_transform_row(post_transform, row_slice);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_tile_shared_categorical<M: MatrixRows>(
    trees: &[FlatTree],
    n_logical_trees: usize,
    leaf_vectors: &[f64],
    tree_vector_offsets: &[usize],
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    matrix: &M,
    tile_row_start: usize,
    global_row_start: usize,
    tile_out: &mut [f64],
    earliest_err_row: &AtomicUsize,
    scratch: &mut ArrayTreeScratch,
    simd_mode: PredictSimdMode,
) {
    let num_outputs = base_scores.len();
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 {
        return;
    }
    if global_row_start >= earliest_err_row.load(Ordering::Relaxed) {
        return;
    }

    for row_slice in tile_out.chunks_exact_mut(num_outputs) {
        row_slice.copy_from_slice(base_scores);
    }

    let mut active_rows = tile_rows;
    for t in 0..n_logical_trees {
        let global_err = earliest_err_row.load(Ordering::Relaxed);
        if global_err != usize::MAX {
            if global_row_start >= global_err {
                return;
            }
            let cap = global_err - global_row_start;
            if cap < active_rows {
                active_rows = cap;
            }
            if active_rows == 0 {
                return;
            }
        }

        let tree = &trees[t * num_outputs];
        let tree_probs = shared_tree_probs(tree, leaf_vectors, tree_vector_offsets[t], num_outputs);
        if tree.is_fast_numerical() {
            if global_err != usize::MAX {
                continue;
            }
            eval_numerical_tree_tile_shared(
                tree,
                tree_probs,
                matrix,
                tile_row_start,
                &mut tile_out[..active_rows * num_outputs],
                num_outputs,
                scratch,
                simd_mode,
            );
        } else {
            for lr in 0..active_rows {
                let gr = global_row_start + lr;
                if gr >= earliest_err_row.load(Ordering::Relaxed) {
                    active_rows = lr;
                    break;
                }
                match eval_tree_general_leaf(tree, matrix.row(tile_row_start + lr)) {
                    Ok(leaf) => {
                        acc_shared_probs_1(
                            &mut tile_out[lr * num_outputs..(lr + 1) * num_outputs],
                            leaf.right_child_or_leaf_id,
                            tree_probs,
                            num_outputs,
                        );
                    }
                    Err(_) => {
                        earliest_err_row.fetch_min(gr, Ordering::Relaxed);
                        active_rows = lr;
                        break;
                    }
                }
            }
            if active_rows == 0 {
                return;
            }
        }
    }

    if active_rows == tile_rows
        && !raw_margin
        && earliest_err_row.load(Ordering::Relaxed) == usize::MAX
    {
        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
            apply_post_transform_row(post_transform, row_slice);
        }
    }
}

/// Computes the minimum parallel row grain balancing thread wake overhead and work distribution.
#[inline]
fn infer_min_grain(n_rows: usize, n_trees: usize) -> usize {
    let trees = n_trees.max(1);
    #[cfg(not(miri))]
    {
        if n_rows.saturating_mul(trees) < PARALLEL_EVAL_WORK {
            n_rows
        } else {
            (PARALLEL_EVAL_WORK / trees).clamp(INFER_ROW_TILE, 256)
        }
    }
    #[cfg(miri)]
    {
        if n_rows.saturating_mul(trees) < PARALLEL_EVAL_WORK {
            n_rows
        } else {
            16
        }
    }
}

/// Computes a work-proportional and tree-working-set-amortized minimum parallel row grain for
/// [`FlatTree`] batch prediction, ensuring each active worker both has enough compute to amortize
/// barrier wake and enough rows to amortize streaming the ensemble's node footprint from L3
/// without hardcoding host core counts.
#[inline]
fn infer_flat_min_grain(n_rows: usize, trees: &[FlatTree]) -> usize {
    let mut work_per_row = 0usize;
    let mut total_nodes = 0usize;
    for t in trees {
        total_nodes = total_nodes.saturating_add(t.nodes().len());
        let d = t.max_depth() as usize;
        let w = if d == 0 {
            1
        } else if d <= ARRAY_TREE_MAX_DEPTH {
            d
        } else {
            ARRAY_TREE_MAX_DEPTH + (d - ARRAY_TREE_MAX_DEPTH) * 2
        };
        work_per_row = work_per_row.saturating_add(w);
    }
    let work_per_row = work_per_row.max(1);
    let total_work = n_rows.saturating_mul(work_per_row);
    #[cfg(not(miri))]
    {
        if total_work < PARALLEL_FLAT_WORK_PER_THREAD {
            n_rows
        } else {
            let compute_grain =
                (PARALLEL_FLAT_WORK_PER_THREAD / work_per_row).clamp(INFER_ROW_TILE, 1024);
            // `B_worker` rows touch `O(64 + B_worker * (D - 6))` nodes rather than streaming the
            // entire ensemble linearly; cap memory-amortization grain at `256` rows so 1,024-row
            // `d=12/16` queries scale across parallel workers instead of staying single-threaded.
            let mem_grain = (total_nodes / 1024).min(256);
            compute_grain.max(mem_grain)
        }
    }
    #[cfg(miri)]
    {
        let _ = total_nodes;
        if total_work < PARALLEL_FLAT_WORK_PER_THREAD {
            n_rows
        } else {
            16
        }
    }
}

/// Evaluates one [`ObliviousSplit`] with full routing semantics (`DEFAULT_LEFT`, `CATEGORICAL`,
/// `STRICT_LT`, `ZERO_AS_MISSING`, `CAT_RIGHT_BITSET`), returning `None` iff a categorical split
/// receives a finite non-integer float.
#[inline]
fn oblivious_split_go_left_general(
    split: &ObliviousSplit,
    cat_bitsets: &[u64],
    raw_val: f64,
) -> Option<bool> {
    if split.is_categorical() {
        if raw_val.is_nan() {
            return Some(split.default_left());
        }
        let v = canonicalize_f64(raw_val);
        if v.fract() != 0.0 {
            return None;
        }
        if split.is_cat_right_bitset() {
            if v < 0.0 || v > f64::from(u32::MAX) {
                Some(true)
            } else {
                let code = v as u32;
                let word_idx = (code >> 6) as usize;
                let in_right = word_idx < usize::from(split.cat_bitset_words)
                    && ((cat_bitsets[(split.cat_bitset_offset as usize) + word_idx]
                        >> (code & 63))
                        & 1)
                        != 0;
                Some(!in_right)
            }
        } else if v < 0.0 || v > f64::from(u32::MAX) {
            Some(split.default_left())
        } else {
            let code = v as u32;
            let word_idx = (code >> 6) as usize;
            if word_idx >= usize::from(split.cat_bitset_words) {
                Some(split.default_left())
            } else {
                let word = cat_bitsets[(split.cat_bitset_offset as usize) + word_idx];
                Some(((word >> (code & 63)) & 1) != 0)
            }
        }
    } else {
        let is_missing = raw_val.is_nan()
            || (split.is_zero_as_missing() && raw_val.abs() <= LGB_ZERO_AS_MISSING_THRESHOLD);
        if is_missing {
            Some(split.default_left())
        } else if split.is_strict_lt() {
            Some(raw_val < split.threshold)
        } else {
            Some(raw_val <= split.threshold)
        }
    }
}

/// Evaluates an [`ObliviousTree`] on one row with full flag support, returning the MSB-first
/// leaf index `0..(1 << depth)` or `Err((feature, val))` on a non-integer categorical input.
#[inline]
fn eval_oblivious_general_leaf<R: RowHandle>(
    tree: &ObliviousTree,
    row: R,
) -> core::result::Result<u32, (u32, f64)> {
    let bitsets = tree.cat_bitsets();
    let mut idx = 0u32;
    for split in tree.splits() {
        let val = row.feature_f64(split.feature as usize);
        let go_left =
            oblivious_split_go_left_general(split, bitsets, val).ok_or((split.feature, val))?;
        idx = (idx << 1) | u32::from(!go_left);
    }
    Ok(idx)
}

/// Evaluates a validated pure-numerical (`!has_categorical && !has_zero_as_missing`)
/// [`ObliviousTree`] on one row using branchless IEEE-754 comparisons.
#[inline]
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn eval_oblivious_numerical_leaf_1<R: RowHandle>(tree: &ObliviousTree, row: R) -> u32 {
    let mut idx = 0u32;
    for split in tree.splits() {
        let v = row.feature_f64(split.feature as usize);
        let thresh = split.threshold;
        let go_right = match (split.is_strict_lt(), !split.default_left()) {
            (false, false) => v > thresh,
            (false, true) => !(v <= thresh),
            (true, false) => v >= thresh,
            (true, true) => !(v < thresh),
        };
        idx = (idx << 1) | u32::from(go_right);
    }
    idx
}

/// Compact 32-byte aligned narrowed `f32` level descriptors for AVX2 `ObliviousTree` evaluation.
///
/// Every finite `f32` comparison (`<=` or `<`) against an arbitrary `f64` split threshold narrows
/// losslessly (`0` ULP) to a single `f32` `<=` threshold via [`narrow_threshold_f64_to_f32_le`].
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
#[derive(Clone, Copy)]
pub(super) struct ObliviousTreeF32 {
    pub(super) thresholds: [f32; MAX_OBLIVIOUS_DEPTH],
    pub(super) features: [u32; MAX_OBLIVIOUS_DEPTH],
    pub(super) def_right: [bool; MAX_OBLIVIOUS_DEPTH],
    pub(super) depth: usize,
    pub(super) any_default_right: bool,
}

#[cfg(target_arch = "x86_64")]
impl ObliviousTreeF32 {
    #[inline]
    pub(super) const fn empty() -> Self {
        Self {
            thresholds: [f32::INFINITY; MAX_OBLIVIOUS_DEPTH],
            features: [0; MAX_OBLIVIOUS_DEPTH],
            def_right: [false; MAX_OBLIVIOUS_DEPTH],
            depth: 0,
            any_default_right: false,
        }
    }

    #[inline]
    pub(super) fn load_from_oblivious(&mut self, tree: &ObliviousTree) {
        debug_assert!(tree.is_fast_numerical());
        let splits = tree.splits();
        let depth = splits.len();
        debug_assert!(depth <= MAX_OBLIVIOUS_DEPTH);
        let mut any_dr = false;
        for (lvl, split) in splits.iter().enumerate() {
            let dr = !split.default_left();
            any_dr |= dr;
            self.thresholds[lvl] =
                narrow_threshold_f64_to_f32_le(split.threshold, split.is_strict_lt());
            self.features[lvl] = split.feature;
            self.def_right[lvl] = dr;
        }
        self.depth = depth;
        self.any_default_right = any_dr;
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod avx2_oblivious_f32 {
    use super::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn loadu_f32x8(chunk: &[f32; 8]) -> __m256 {
        let ptr = core::ptr::from_ref(chunk).cast::<f32>();
        // SAFETY: `chunk` is a live `&[f32; 8]` (32 bytes, full provenance); `_mm256_loadu_ps`
        // allows unaligned 32-byte loads.
        unsafe { _mm256_loadu_ps(ptr) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn gather_f32(base: *const f32, indices: __m256i) -> __m256 {
        // SAFETY: Caller guarantees every `i32` lane in `indices` is non-negative and within
        // the live `&[f32]` slice from which `base` was derived.
        unsafe { _mm256_i32gather_ps::<4>(base, indices) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn gather_f64x4(base: *const f64, indices: __m128i) -> __m256d {
        // SAFETY: Caller guarantees every `i32` lane in `indices` is in `0..(1 << depth)` within
        // the live `leaf_values` slice from which `base` was derived.
        unsafe { _mm256_i32gather_pd::<8>(base, indices) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn add_store_f64x4(dst: &mut [f64; 4], vals: __m256d) {
        let ptr = core::ptr::from_mut(dst).cast::<f64>();
        // SAFETY: `dst` is a live exclusive reference to `[f64; 4]` (32 bytes, full provenance).
        let cur = unsafe { _mm256_loadu_pd(ptr) };
        let sum = _mm256_add_pd(cur, vals);
        // SAFETY: `dst` is a live exclusive reference to `[f64; 4]` (32 bytes, full provenance).
        unsafe { _mm256_storeu_pd(ptr, sum) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn store_u32x8(dst: &mut [u32; 8], v: __m256i) {
        let ptr = core::ptr::from_mut(dst).cast::<__m256i>();
        // SAFETY: `dst` is a live exclusive reference to `[u32; 8]` (32 bytes, full provenance).
        unsafe { _mm256_storeu_si256(ptr, v) };
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn cmp_level_go_right<const MIXED_DEF: bool>(
        vals: __m256,
        thresh: __m256,
        dr: bool,
    ) -> __m256i {
        let mask = if MIXED_DEF && dr {
            _mm256_cmp_ps::<_CMP_NLE_UQ>(vals, thresh)
        } else {
            _mm256_cmp_ps::<_CMP_GT_OQ>(vals, thresh)
        };
        _mm256_castps_si256(mask)
    }

    /// Evaluates 16 `RowMajor<f32>` rows across compile-time depth `D` (`1..=8`), returning
    /// `(idx_a, idx_b)` with each lane in `0..(1 << D)`.
    ///
    /// # Safety
    /// Caller guarantees `base_a` and `base_b` each derive from a live `&[f32]` covering at least
    /// `8 * n_cols` elements, `8 * n_cols <= i32::MAX as usize`, `D <= arr.depth`, and every
    /// `arr.features[0..D] < n_cols`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn eval_rm_16_const<const D: usize, const MIXED_DEF: bool>(
        arr: &ObliviousTreeF32,
        base_a: *const f32,
        base_b: *const f32,
        row_offsets: __m256i,
    ) -> (__m256i, __m256i) {
        let mut idx_a = _mm256_setzero_si256();
        let mut idx_b = _mm256_setzero_si256();
        for lvl in 0..D {
            let feat_v = _mm256_set1_epi32(arr.features[lvl] as i32);
            let offs = _mm256_add_epi32(row_offsets, feat_v);
            // SAFETY: `offs[k] = k * n_cols + feat < 8 * n_cols`, in bounds of `base_a`.
            let va = unsafe { gather_f32(base_a, offs) };
            // SAFETY: `offs[k] < 8 * n_cols`, in bounds of `base_b`.
            let vb = unsafe { gather_f32(base_b, offs) };
            let t = _mm256_set1_ps(arr.thresholds[lvl]);
            let dr = arr.def_right[lvl];
            let gra = cmp_level_go_right::<MIXED_DEF>(va, t, dr);
            let grb = cmp_level_go_right::<MIXED_DEF>(vb, t, dr);
            idx_a = _mm256_sub_epi32(_mm256_slli_epi32::<1>(idx_a), gra);
            idx_b = _mm256_sub_epi32(_mm256_slli_epi32::<1>(idx_b), grb);
        }
        (idx_a, idx_b)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn eval_rm_8_const<const D: usize, const MIXED_DEF: bool>(
        arr: &ObliviousTreeF32,
        base: *const f32,
        row_offsets: __m256i,
    ) -> __m256i {
        let mut idx = _mm256_setzero_si256();
        for lvl in 0..D {
            let feat_v = _mm256_set1_epi32(arr.features[lvl] as i32);
            let offs = _mm256_add_epi32(row_offsets, feat_v);
            // SAFETY: `offs[k] = k * n_cols + feat < 8 * n_cols`, in bounds of `base`.
            let v = unsafe { gather_f32(base, offs) };
            let t = _mm256_set1_ps(arr.thresholds[lvl]);
            let gr = cmp_level_go_right::<MIXED_DEF>(v, t, arr.def_right[lvl]);
            idx = _mm256_sub_epi32(_mm256_slli_epi32::<1>(idx), gr);
        }
        idx
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn eval_rm_16_dyn<const MIXED_DEF: bool>(
        arr: &ObliviousTreeF32,
        base_a: *const f32,
        base_b: *const f32,
        row_offsets: __m256i,
    ) -> (__m256i, __m256i) {
        let mut idx_a = _mm256_setzero_si256();
        let mut idx_b = _mm256_setzero_si256();
        for lvl in 0..arr.depth {
            let feat_v = _mm256_set1_epi32(arr.features[lvl] as i32);
            let offs = _mm256_add_epi32(row_offsets, feat_v);
            // SAFETY: `offs[k] = k * n_cols + feat < 8 * n_cols`, in bounds of `base_a`.
            let va = unsafe { gather_f32(base_a, offs) };
            // SAFETY: `offs[k] < 8 * n_cols`, in bounds of `base_b`.
            let vb = unsafe { gather_f32(base_b, offs) };
            let t = _mm256_set1_ps(arr.thresholds[lvl]);
            let dr = arr.def_right[lvl];
            let gra = cmp_level_go_right::<MIXED_DEF>(va, t, dr);
            let grb = cmp_level_go_right::<MIXED_DEF>(vb, t, dr);
            idx_a = _mm256_sub_epi32(_mm256_slli_epi32::<1>(idx_a), gra);
            idx_b = _mm256_sub_epi32(_mm256_slli_epi32::<1>(idx_b), grb);
        }
        (idx_a, idx_b)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn eval_rm_8_dyn<const MIXED_DEF: bool>(
        arr: &ObliviousTreeF32,
        base: *const f32,
        row_offsets: __m256i,
    ) -> __m256i {
        let mut idx = _mm256_setzero_si256();
        for lvl in 0..arr.depth {
            let feat_v = _mm256_set1_epi32(arr.features[lvl] as i32);
            let offs = _mm256_add_epi32(row_offsets, feat_v);
            // SAFETY: `offs[k] = k * n_cols + feat < 8 * n_cols`, in bounds of `base`.
            let v = unsafe { gather_f32(base, offs) };
            let t = _mm256_set1_ps(arr.thresholds[lvl]);
            let gr = cmp_level_go_right::<MIXED_DEF>(v, t, arr.def_right[lvl]);
            idx = _mm256_sub_epi32(_mm256_slli_epi32::<1>(idx), gr);
        }
        idx
    }

    #[inline(always)]
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    unsafe fn eval_rm_1_scalar<const MIXED_DEF: bool>(arr: &ObliviousTreeF32, row: &[f32]) -> u32 {
        let mut idx = 0u32;
        for lvl in 0..arr.depth {
            let feat = arr.features[lvl] as usize;
            // SAFETY: Caller guarantees every `arr.features[lvl] < row.len()`.
            let val = unsafe { *row.get_unchecked(feat) };
            let thresh = arr.thresholds[lvl];
            let go_right = if MIXED_DEF && arr.def_right[lvl] {
                !(val <= thresh)
            } else {
                val > thresh
            };
            idx = (idx << 1) | u32::from(go_right);
        }
        idx
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn eval_cm_16_const<const D: usize, const MIXED_DEF: bool>(
        arr: &ObliviousTreeF32,
        cols: &[&[f32]; MAX_OBLIVIOUS_DEPTH],
        lr: usize,
    ) -> (__m256i, __m256i) {
        let mut idx_a = _mm256_setzero_si256();
        let mut idx_b = _mm256_setzero_si256();
        for lvl in 0..D {
            let col = cols[lvl];
            let va = loadu_f32x8(col[lr..lr + 8].try_into().unwrap());
            let vb = loadu_f32x8(col[lr + 8..lr + 16].try_into().unwrap());
            let t = _mm256_set1_ps(arr.thresholds[lvl]);
            let dr = arr.def_right[lvl];
            let gra = cmp_level_go_right::<MIXED_DEF>(va, t, dr);
            let grb = cmp_level_go_right::<MIXED_DEF>(vb, t, dr);
            idx_a = _mm256_sub_epi32(_mm256_slli_epi32::<1>(idx_a), gra);
            idx_b = _mm256_sub_epi32(_mm256_slli_epi32::<1>(idx_b), grb);
        }
        (idx_a, idx_b)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn eval_cm_8_const<const D: usize, const MIXED_DEF: bool>(
        arr: &ObliviousTreeF32,
        cols: &[&[f32]; MAX_OBLIVIOUS_DEPTH],
        lr: usize,
    ) -> __m256i {
        let mut idx = _mm256_setzero_si256();
        for lvl in 0..D {
            let col = cols[lvl];
            let v = loadu_f32x8(col[lr..lr + 8].try_into().unwrap());
            let t = _mm256_set1_ps(arr.thresholds[lvl]);
            let gr = cmp_level_go_right::<MIXED_DEF>(v, t, arr.def_right[lvl]);
            idx = _mm256_sub_epi32(_mm256_slli_epi32::<1>(idx), gr);
        }
        idx
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn eval_cm_16_dyn<const MIXED_DEF: bool>(
        arr: &ObliviousTreeF32,
        cols: &[&[f32]; MAX_OBLIVIOUS_DEPTH],
        lr: usize,
    ) -> (__m256i, __m256i) {
        let mut idx_a = _mm256_setzero_si256();
        let mut idx_b = _mm256_setzero_si256();
        for lvl in 0..arr.depth {
            let col = cols[lvl];
            let va = loadu_f32x8(col[lr..lr + 8].try_into().unwrap());
            let vb = loadu_f32x8(col[lr + 8..lr + 16].try_into().unwrap());
            let t = _mm256_set1_ps(arr.thresholds[lvl]);
            let dr = arr.def_right[lvl];
            let gra = cmp_level_go_right::<MIXED_DEF>(va, t, dr);
            let grb = cmp_level_go_right::<MIXED_DEF>(vb, t, dr);
            idx_a = _mm256_sub_epi32(_mm256_slli_epi32::<1>(idx_a), gra);
            idx_b = _mm256_sub_epi32(_mm256_slli_epi32::<1>(idx_b), grb);
        }
        (idx_a, idx_b)
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn eval_cm_8_dyn<const MIXED_DEF: bool>(
        arr: &ObliviousTreeF32,
        cols: &[&[f32]; MAX_OBLIVIOUS_DEPTH],
        lr: usize,
    ) -> __m256i {
        let mut idx = _mm256_setzero_si256();
        for lvl in 0..arr.depth {
            let col = cols[lvl];
            let v = loadu_f32x8(col[lr..lr + 8].try_into().unwrap());
            let t = _mm256_set1_ps(arr.thresholds[lvl]);
            let gr = cmp_level_go_right::<MIXED_DEF>(v, t, arr.def_right[lvl]);
            idx = _mm256_sub_epi32(_mm256_slli_epi32::<1>(idx), gr);
        }
        idx
    }

    #[inline(always)]
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    fn eval_cm_1_scalar<const MIXED_DEF: bool>(
        arr: &ObliviousTreeF32,
        cols: &[&[f32]; MAX_OBLIVIOUS_DEPTH],
        lr: usize,
    ) -> u32 {
        let mut idx = 0u32;
        for lvl in 0..arr.depth {
            let val = cols[lvl][lr];
            let thresh = arr.thresholds[lvl];
            let go_right = if MIXED_DEF && arr.def_right[lvl] {
                !(val <= thresh)
            } else {
                val > thresh
            };
            idx = (idx << 1) | u32::from(go_right);
        }
        idx
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn acc_scalar_16(leaf_ptr: *const f64, idx_a: __m256i, idx_b: __m256i, dst: &mut [f64]) {
        let lo_a = _mm256_castsi256_si128(idx_a);
        let hi_a = _mm256_extracti128_si256::<1>(idx_a);
        let lo_b = _mm256_castsi256_si128(idx_b);
        let hi_b = _mm256_extracti128_si256::<1>(idx_b);
        // SAFETY: Every lane in `idx_a` is in `0..(1 << depth) <= leaf_values.len()`.
        let va0 = unsafe { gather_f64x4(leaf_ptr, lo_a) };
        // SAFETY: Every lane in `idx_a` is in `0..(1 << depth) <= leaf_values.len()`.
        let va1 = unsafe { gather_f64x4(leaf_ptr, hi_a) };
        // SAFETY: Every lane in `idx_b` is in `0..(1 << depth) <= leaf_values.len()`.
        let vb0 = unsafe { gather_f64x4(leaf_ptr, lo_b) };
        // SAFETY: Every lane in `idx_b` is in `0..(1 << depth) <= leaf_values.len()`.
        let vb1 = unsafe { gather_f64x4(leaf_ptr, hi_b) };
        add_store_f64x4((&mut dst[0..4]).try_into().unwrap(), va0);
        add_store_f64x4((&mut dst[4..8]).try_into().unwrap(), va1);
        add_store_f64x4((&mut dst[8..12]).try_into().unwrap(), vb0);
        add_store_f64x4((&mut dst[12..16]).try_into().unwrap(), vb1);
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn acc_scalar_8(leaf_ptr: *const f64, idx: __m256i, dst: &mut [f64]) {
        let lo = _mm256_castsi256_si128(idx);
        let hi = _mm256_extracti128_si256::<1>(idx);
        // SAFETY: Every lane in `idx` is in `0..(1 << depth) <= leaf_values.len()`.
        let v0 = unsafe { gather_f64x4(leaf_ptr, lo) };
        // SAFETY: Every lane in `idx` is in `0..(1 << depth) <= leaf_values.len()`.
        let v1 = unsafe { gather_f64x4(leaf_ptr, hi) };
        add_store_f64x4((&mut dst[0..4]).try_into().unwrap(), v0);
        add_store_f64x4((&mut dst[4..8]).try_into().unwrap(), v1);
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    unsafe fn eval_rm_tile_scalar_impl<const D: usize, const MIXED_DEF: bool>(
        arr: &ObliviousTreeF32,
        leaf_values: &[f64],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
    ) {
        let tile_rows = tile_out.len();
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let n = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, n, 2 * n, 3 * n, 4 * n, 5 * n, 6 * n, 7 * n);
        let leaf_ptr = leaf_values.as_ptr();

        let mut lr = 0usize;
        while lr + 16 <= tile_rows {
            let base_a = tile_data[lr * n_cols..].as_ptr();
            let base_b = tile_data[(lr + 8) * n_cols..].as_ptr();
            let (idx_a, idx_b) = if D > 0 {
                // SAFETY: Caller guarantees `8 * n_cols <= i32::MAX`, features `< n_cols`, and
                // `tile_data` covers `tile_rows * n_cols` elements.
                unsafe { eval_rm_16_const::<D, MIXED_DEF>(arr, base_a, base_b, row_offsets) }
            } else {
                // SAFETY: Caller guarantees `8 * n_cols <= i32::MAX`, features `< n_cols`, and
                // `tile_data` covers `tile_rows * n_cols` elements.
                unsafe { eval_rm_16_dyn::<MIXED_DEF>(arr, base_a, base_b, row_offsets) }
            };
            // SAFETY: `leaf_values.len() >= (1 << arr.depth)` and every lane is in `0..(1 << depth)`.
            unsafe { acc_scalar_16(leaf_ptr, idx_a, idx_b, &mut tile_out[lr..lr + 16]) };
            lr += 16;
        }
        if lr + 8 <= tile_rows {
            let base = tile_data[lr * n_cols..].as_ptr();
            let idx = if D > 0 {
                // SAFETY: `tile_data[lr * n_cols..]` covers at least `8 * n_cols` elements.
                unsafe { eval_rm_8_const::<D, MIXED_DEF>(arr, base, row_offsets) }
            } else {
                // SAFETY: `tile_data[lr * n_cols..]` covers at least `8 * n_cols` elements.
                unsafe { eval_rm_8_dyn::<MIXED_DEF>(arr, base, row_offsets) }
            };
            // SAFETY: `leaf_values.len() >= (1 << arr.depth)` and every lane is in `0..(1 << depth)`.
            unsafe { acc_scalar_8(leaf_ptr, idx, &mut tile_out[lr..lr + 8]) };
            lr += 8;
        }
        while lr < tile_rows {
            let row = &tile_data[lr * n_cols..(lr + 1) * n_cols];
            // SAFETY: Caller guarantees every `arr.features[lvl] < n_cols == row.len()`.
            let lid = unsafe { eval_rm_1_scalar::<MIXED_DEF>(arr, row) } as usize;
            tile_out[lr] += leaf_values[lid];
            lr += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    unsafe fn eval_rm_tile_vector_impl<const D: usize, const MIXED_DEF: bool>(
        arr: &ObliviousTreeF32,
        leaf_values: &[f64],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
    ) {
        let tile_rows = tile_out.len() / num_outputs;
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let n = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, n, 2 * n, 3 * n, 4 * n, 5 * n, 6 * n, 7 * n);

        let mut lids_a = [0u32; 8];
        let mut lids_b = [0u32; 8];
        let mut lr = 0usize;
        while lr + 16 <= tile_rows {
            let base_a = tile_data[lr * n_cols..].as_ptr();
            let base_b = tile_data[(lr + 8) * n_cols..].as_ptr();
            let (idx_a, idx_b) = if D > 0 {
                // SAFETY: Caller guarantees `8 * n_cols <= i32::MAX`, features `< n_cols`, and
                // `tile_data` covers `tile_rows * n_cols` elements.
                unsafe { eval_rm_16_const::<D, MIXED_DEF>(arr, base_a, base_b, row_offsets) }
            } else {
                // SAFETY: Caller guarantees `8 * n_cols <= i32::MAX`, features `< n_cols`, and
                // `tile_data` covers `tile_rows * n_cols` elements.
                unsafe { eval_rm_16_dyn::<MIXED_DEF>(arr, base_a, base_b, row_offsets) }
            };
            store_u32x8(&mut lids_a, idx_a);
            store_u32x8(&mut lids_b, idx_b);
            acc_shared_probs_8(
                &mut tile_out[lr * num_outputs..(lr + 8) * num_outputs],
                &lids_a,
                leaf_values,
                num_outputs,
            );
            acc_shared_probs_8(
                &mut tile_out[(lr + 8) * num_outputs..(lr + 16) * num_outputs],
                &lids_b,
                leaf_values,
                num_outputs,
            );
            lr += 16;
        }
        if lr + 8 <= tile_rows {
            let base = tile_data[lr * n_cols..].as_ptr();
            let idx = if D > 0 {
                // SAFETY: `tile_data[lr * n_cols..]` covers at least `8 * n_cols` elements.
                unsafe { eval_rm_8_const::<D, MIXED_DEF>(arr, base, row_offsets) }
            } else {
                // SAFETY: `tile_data[lr * n_cols..]` covers at least `8 * n_cols` elements.
                unsafe { eval_rm_8_dyn::<MIXED_DEF>(arr, base, row_offsets) }
            };
            store_u32x8(&mut lids_a, idx);
            acc_shared_probs_8(
                &mut tile_out[lr * num_outputs..(lr + 8) * num_outputs],
                &lids_a,
                leaf_values,
                num_outputs,
            );
            lr += 8;
        }
        while lr < tile_rows {
            let row = &tile_data[lr * n_cols..(lr + 1) * n_cols];
            // SAFETY: Caller guarantees every `arr.features[lvl] < n_cols == row.len()`.
            let lid = unsafe { eval_rm_1_scalar::<MIXED_DEF>(arr, row) };
            acc_shared_probs_1(
                &mut tile_out[lr * num_outputs..(lr + 1) * num_outputs],
                lid,
                leaf_values,
                num_outputs,
            );
            lr += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_rm_tile_multi_channel_impl<const MIXED_DEF: bool>(
        arr: &ObliviousTreeF32,
        leaf_values: &[f64],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
        out_idx: usize,
    ) {
        let tile_rows = tile_out.len() / num_outputs;
        let tile_data = &data[row_start * n_cols..(row_start + tile_rows) * n_cols];
        let n = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, n, 2 * n, 3 * n, 4 * n, 5 * n, 6 * n, 7 * n);

        let mut lids_a = [0u32; 8];
        let mut lids_b = [0u32; 8];
        let mut lr = 0usize;
        while lr + 16 <= tile_rows {
            let base_a = tile_data[lr * n_cols..].as_ptr();
            let base_b = tile_data[(lr + 8) * n_cols..].as_ptr();
            // SAFETY: Caller guarantees row/feature bounds and `8 * n_cols <= i32::MAX`.
            let (idx_a, idx_b) =
                unsafe { eval_rm_16_dyn::<MIXED_DEF>(arr, base_a, base_b, row_offsets) };
            store_u32x8(&mut lids_a, idx_a);
            store_u32x8(&mut lids_b, idx_b);
            for (lane, &lid) in lids_a.iter().enumerate() {
                tile_out[(lr + lane) * num_outputs + out_idx] += leaf_values[lid as usize];
            }
            for (lane, &lid) in lids_b.iter().enumerate() {
                tile_out[(lr + 8 + lane) * num_outputs + out_idx] += leaf_values[lid as usize];
            }
            lr += 16;
        }
        if lr + 8 <= tile_rows {
            let base = tile_data[lr * n_cols..].as_ptr();
            // SAFETY: `tile_data[lr * n_cols..]` covers at least `8 * n_cols` elements.
            let idx = unsafe { eval_rm_8_dyn::<MIXED_DEF>(arr, base, row_offsets) };
            store_u32x8(&mut lids_a, idx);
            for (lane, &lid) in lids_a.iter().enumerate() {
                tile_out[(lr + lane) * num_outputs + out_idx] += leaf_values[lid as usize];
            }
            lr += 8;
        }
        while lr < tile_rows {
            let row = &tile_data[lr * n_cols..(lr + 1) * n_cols];
            // SAFETY: Caller guarantees every `arr.features[lvl] < n_cols`.
            let lid = unsafe { eval_rm_1_scalar::<MIXED_DEF>(arr, row) } as usize;
            tile_out[lr * num_outputs + out_idx] += leaf_values[lid];
            lr += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    unsafe fn eval_cm_tile_scalar_impl<const D: usize, const MIXED_DEF: bool>(
        arr: &ObliviousTreeF32,
        leaf_values: &[f64],
        cols: &[&[f32]; MAX_OBLIVIOUS_DEPTH],
        tile_out: &mut [f64],
    ) {
        let tile_rows = tile_out.len();
        let leaf_ptr = leaf_values.as_ptr();
        let mut lr = 0usize;
        while lr + 16 <= tile_rows {
            let (idx_a, idx_b) = if D > 0 {
                eval_cm_16_const::<D, MIXED_DEF>(arr, cols, lr)
            } else {
                eval_cm_16_dyn::<MIXED_DEF>(arr, cols, lr)
            };
            // SAFETY: `leaf_values.len() >= (1 << arr.depth)` and every lane is in `0..(1 << depth)`.
            unsafe { acc_scalar_16(leaf_ptr, idx_a, idx_b, &mut tile_out[lr..lr + 16]) };
            lr += 16;
        }
        if lr + 8 <= tile_rows {
            let idx = if D > 0 {
                eval_cm_8_const::<D, MIXED_DEF>(arr, cols, lr)
            } else {
                eval_cm_8_dyn::<MIXED_DEF>(arr, cols, lr)
            };
            // SAFETY: `leaf_values.len() >= (1 << arr.depth)` and every lane is in `0..(1 << depth)`.
            unsafe { acc_scalar_8(leaf_ptr, idx, &mut tile_out[lr..lr + 8]) };
            lr += 8;
        }
        while lr < tile_rows {
            let lid = eval_cm_1_scalar::<MIXED_DEF>(arr, cols, lr) as usize;
            tile_out[lr] += leaf_values[lid];
            lr += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    unsafe fn eval_cm_tile_vector_impl<const D: usize, const MIXED_DEF: bool>(
        arr: &ObliviousTreeF32,
        leaf_values: &[f64],
        cols: &[&[f32]; MAX_OBLIVIOUS_DEPTH],
        tile_out: &mut [f64],
        num_outputs: usize,
    ) {
        let tile_rows = tile_out.len() / num_outputs;
        let mut lids_a = [0u32; 8];
        let mut lids_b = [0u32; 8];
        let mut lr = 0usize;
        while lr + 16 <= tile_rows {
            let (idx_a, idx_b) = if D > 0 {
                eval_cm_16_const::<D, MIXED_DEF>(arr, cols, lr)
            } else {
                eval_cm_16_dyn::<MIXED_DEF>(arr, cols, lr)
            };
            store_u32x8(&mut lids_a, idx_a);
            store_u32x8(&mut lids_b, idx_b);
            acc_shared_probs_8(
                &mut tile_out[lr * num_outputs..(lr + 8) * num_outputs],
                &lids_a,
                leaf_values,
                num_outputs,
            );
            acc_shared_probs_8(
                &mut tile_out[(lr + 8) * num_outputs..(lr + 16) * num_outputs],
                &lids_b,
                leaf_values,
                num_outputs,
            );
            lr += 16;
        }
        if lr + 8 <= tile_rows {
            let idx = if D > 0 {
                eval_cm_8_const::<D, MIXED_DEF>(arr, cols, lr)
            } else {
                eval_cm_8_dyn::<MIXED_DEF>(arr, cols, lr)
            };
            store_u32x8(&mut lids_a, idx);
            acc_shared_probs_8(
                &mut tile_out[lr * num_outputs..(lr + 8) * num_outputs],
                &lids_a,
                leaf_values,
                num_outputs,
            );
            lr += 8;
        }
        while lr < tile_rows {
            let lid = eval_cm_1_scalar::<MIXED_DEF>(arr, cols, lr);
            acc_shared_probs_1(
                &mut tile_out[lr * num_outputs..(lr + 1) * num_outputs],
                lid,
                leaf_values,
                num_outputs,
            );
            lr += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    unsafe fn eval_cm_tile_multi_channel_impl<const MIXED_DEF: bool>(
        arr: &ObliviousTreeF32,
        leaf_values: &[f64],
        cols: &[&[f32]; MAX_OBLIVIOUS_DEPTH],
        tile_out: &mut [f64],
        num_outputs: usize,
        out_idx: usize,
    ) {
        let tile_rows = tile_out.len() / num_outputs;
        let mut lids_a = [0u32; 8];
        let mut lids_b = [0u32; 8];
        let mut lr = 0usize;
        while lr + 16 <= tile_rows {
            let (idx_a, idx_b) = eval_cm_16_dyn::<MIXED_DEF>(arr, cols, lr);
            store_u32x8(&mut lids_a, idx_a);
            store_u32x8(&mut lids_b, idx_b);
            for (lane, &lid) in lids_a.iter().enumerate() {
                tile_out[(lr + lane) * num_outputs + out_idx] += leaf_values[lid as usize];
            }
            for (lane, &lid) in lids_b.iter().enumerate() {
                tile_out[(lr + 8 + lane) * num_outputs + out_idx] += leaf_values[lid as usize];
            }
            lr += 16;
        }
        if lr + 8 <= tile_rows {
            let idx = eval_cm_8_dyn::<MIXED_DEF>(arr, cols, lr);
            store_u32x8(&mut lids_a, idx);
            for (lane, &lid) in lids_a.iter().enumerate() {
                tile_out[(lr + lane) * num_outputs + out_idx] += leaf_values[lid as usize];
            }
            lr += 8;
        }
        while lr < tile_rows {
            let lid = eval_cm_1_scalar::<MIXED_DEF>(arr, cols, lr) as usize;
            tile_out[lr * num_outputs + out_idx] += leaf_values[lid];
            lr += 1;
        }
    }

    type RmScalarFn = unsafe fn(&ObliviousTreeF32, &[f64], &[f32], usize, usize, &mut [f64]);
    type RmVectorFn = unsafe fn(&ObliviousTreeF32, &[f64], &[f32], usize, usize, &mut [f64], usize);
    type CmScalarFn =
        unsafe fn(&ObliviousTreeF32, &[f64], &[&[f32]; MAX_OBLIVIOUS_DEPTH], &mut [f64]);
    type CmVectorFn =
        unsafe fn(&ObliviousTreeF32, &[f64], &[&[f32]; MAX_OBLIVIOUS_DEPTH], &mut [f64], usize);

    pub(super) fn eval_rm_scalar(
        arr: &ObliviousTreeF32,
        leaf_values: &[f64],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
    ) {
        assert!(std::arch::is_x86_feature_detected!("avx2"));
        assert!((1..=MAX_OBLIVIOUS_DEPTH).contains(&arr.depth));
        assert!(leaf_values.len() >= (1usize << arr.depth));
        assert!(n_cols <= (i32::MAX as usize) / 8);
        assert!(
            row_start
                .checked_add(tile_out.len())
                .and_then(|end| end.checked_mul(n_cols))
                .is_some_and(|n| n <= data.len())
        );
        for &feat in &arr.features[..arr.depth] {
            assert!((feat as usize) < n_cols);
        }
        let f: RmScalarFn = match (arr.depth, arr.any_default_right) {
            (1, false) => eval_rm_tile_scalar_impl::<1, false>,
            (1, true) => eval_rm_tile_scalar_impl::<1, true>,
            (2, false) => eval_rm_tile_scalar_impl::<2, false>,
            (2, true) => eval_rm_tile_scalar_impl::<2, true>,
            (3, false) => eval_rm_tile_scalar_impl::<3, false>,
            (3, true) => eval_rm_tile_scalar_impl::<3, true>,
            (4, false) => eval_rm_tile_scalar_impl::<4, false>,
            (4, true) => eval_rm_tile_scalar_impl::<4, true>,
            (5, false) => eval_rm_tile_scalar_impl::<5, false>,
            (5, true) => eval_rm_tile_scalar_impl::<5, true>,
            (6, false) => eval_rm_tile_scalar_impl::<6, false>,
            (6, true) => eval_rm_tile_scalar_impl::<6, true>,
            (7, false) => eval_rm_tile_scalar_impl::<7, false>,
            (7, true) => eval_rm_tile_scalar_impl::<7, true>,
            (8, false) => eval_rm_tile_scalar_impl::<8, false>,
            (8, true) => eval_rm_tile_scalar_impl::<8, true>,
            (_, false) => eval_rm_tile_scalar_impl::<0, false>,
            (_, true) => eval_rm_tile_scalar_impl::<0, true>,
        };
        // SAFETY: Upfront `assert!`s verify AVX2 support, depth, leaf table, row, and feature bounds.
        unsafe { f(arr, leaf_values, data, n_cols, row_start, tile_out) };
    }

    pub(super) fn eval_rm_vector(
        arr: &ObliviousTreeF32,
        leaf_values: &[f64],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
    ) {
        assert!(std::arch::is_x86_feature_detected!("avx2"));
        assert!((1..=MAX_OBLIVIOUS_DEPTH).contains(&arr.depth));
        assert!(num_outputs >= 2 && tile_out.len().is_multiple_of(num_outputs));
        assert!(leaf_values.len() >= (1usize << arr.depth) * num_outputs);
        assert!(n_cols <= (i32::MAX as usize) / 8);
        let tile_rows = tile_out.len() / num_outputs;
        assert!(
            row_start
                .checked_add(tile_rows)
                .and_then(|end| end.checked_mul(n_cols))
                .is_some_and(|n| n <= data.len())
        );
        for &feat in &arr.features[..arr.depth] {
            assert!((feat as usize) < n_cols);
        }
        let f: RmVectorFn = match (arr.depth, arr.any_default_right) {
            (1, false) => eval_rm_tile_vector_impl::<1, false>,
            (1, true) => eval_rm_tile_vector_impl::<1, true>,
            (2, false) => eval_rm_tile_vector_impl::<2, false>,
            (2, true) => eval_rm_tile_vector_impl::<2, true>,
            (3, false) => eval_rm_tile_vector_impl::<3, false>,
            (3, true) => eval_rm_tile_vector_impl::<3, true>,
            (4, false) => eval_rm_tile_vector_impl::<4, false>,
            (4, true) => eval_rm_tile_vector_impl::<4, true>,
            (5, false) => eval_rm_tile_vector_impl::<5, false>,
            (5, true) => eval_rm_tile_vector_impl::<5, true>,
            (6, false) => eval_rm_tile_vector_impl::<6, false>,
            (6, true) => eval_rm_tile_vector_impl::<6, true>,
            (7, false) => eval_rm_tile_vector_impl::<7, false>,
            (7, true) => eval_rm_tile_vector_impl::<7, true>,
            (8, false) => eval_rm_tile_vector_impl::<8, false>,
            (8, true) => eval_rm_tile_vector_impl::<8, true>,
            (_, false) => eval_rm_tile_vector_impl::<0, false>,
            (_, true) => eval_rm_tile_vector_impl::<0, true>,
        };
        // SAFETY: Upfront `assert!`s verify AVX2 support, depth, leaf table, row, and feature bounds.
        unsafe {
            f(
                arr,
                leaf_values,
                data,
                n_cols,
                row_start,
                tile_out,
                num_outputs,
            )
        };
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_rm_multi_channel(
        arr: &ObliviousTreeF32,
        leaf_values: &[f64],
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
        out_idx: usize,
    ) {
        assert!(std::arch::is_x86_feature_detected!("avx2"));
        assert!((1..=MAX_OBLIVIOUS_DEPTH).contains(&arr.depth));
        assert!(
            num_outputs >= 2 && out_idx < num_outputs && tile_out.len().is_multiple_of(num_outputs)
        );
        assert!(leaf_values.len() >= (1usize << arr.depth));
        assert!(n_cols <= (i32::MAX as usize) / 8);
        let tile_rows = tile_out.len() / num_outputs;
        assert!(
            row_start
                .checked_add(tile_rows)
                .and_then(|end| end.checked_mul(n_cols))
                .is_some_and(|n| n <= data.len())
        );
        for &feat in &arr.features[..arr.depth] {
            assert!((feat as usize) < n_cols);
        }
        if arr.any_default_right {
            // SAFETY: Upfront `assert!`s verify AVX2 support and all bounds.
            unsafe {
                eval_rm_tile_multi_channel_impl::<true>(
                    arr,
                    leaf_values,
                    data,
                    n_cols,
                    row_start,
                    tile_out,
                    num_outputs,
                    out_idx,
                );
            }
        } else {
            // SAFETY: Upfront `assert!`s verify AVX2 support and all bounds.
            unsafe {
                eval_rm_tile_multi_channel_impl::<false>(
                    arr,
                    leaf_values,
                    data,
                    n_cols,
                    row_start,
                    tile_out,
                    num_outputs,
                    out_idx,
                );
            }
        }
    }

    fn collect_cm_cols<'a, M: MatrixRows>(
        arr: &ObliviousTreeF32,
        matrix: &'a M,
        row_start: usize,
        tile_rows: usize,
    ) -> [&'a [f32]; MAX_OBLIVIOUS_DEPTH] {
        let mut cols: [&[f32]; MAX_OBLIVIOUS_DEPTH] = [&[]; MAX_OBLIVIOUS_DEPTH];
        for lvl in 0..arr.depth {
            let full = matrix
                .col_major_f32_col(arr.features[lvl] as usize)
                .expect("validated ColMajor<f32> column missing");
            cols[lvl] = &full[row_start..row_start + tile_rows];
        }
        cols
    }

    pub(super) fn eval_cm_scalar<M: MatrixRows>(
        arr: &ObliviousTreeF32,
        leaf_values: &[f64],
        matrix: &M,
        row_start: usize,
        tile_out: &mut [f64],
    ) {
        assert!(std::arch::is_x86_feature_detected!("avx2"));
        assert!((1..=MAX_OBLIVIOUS_DEPTH).contains(&arr.depth));
        assert!(leaf_values.len() >= (1usize << arr.depth));
        let cols = collect_cm_cols(arr, matrix, row_start, tile_out.len());
        let f: CmScalarFn = match (arr.depth, arr.any_default_right) {
            (1, false) => eval_cm_tile_scalar_impl::<1, false>,
            (1, true) => eval_cm_tile_scalar_impl::<1, true>,
            (2, false) => eval_cm_tile_scalar_impl::<2, false>,
            (2, true) => eval_cm_tile_scalar_impl::<2, true>,
            (3, false) => eval_cm_tile_scalar_impl::<3, false>,
            (3, true) => eval_cm_tile_scalar_impl::<3, true>,
            (4, false) => eval_cm_tile_scalar_impl::<4, false>,
            (4, true) => eval_cm_tile_scalar_impl::<4, true>,
            (5, false) => eval_cm_tile_scalar_impl::<5, false>,
            (5, true) => eval_cm_tile_scalar_impl::<5, true>,
            (6, false) => eval_cm_tile_scalar_impl::<6, false>,
            (6, true) => eval_cm_tile_scalar_impl::<6, true>,
            (7, false) => eval_cm_tile_scalar_impl::<7, false>,
            (7, true) => eval_cm_tile_scalar_impl::<7, true>,
            (8, false) => eval_cm_tile_scalar_impl::<8, false>,
            (8, true) => eval_cm_tile_scalar_impl::<8, true>,
            (_, false) => eval_cm_tile_scalar_impl::<0, false>,
            (_, true) => eval_cm_tile_scalar_impl::<0, true>,
        };
        // SAFETY: Upfront `assert!`s verify AVX2 support, depth, leaf table, and column slices.
        unsafe { f(arr, leaf_values, &cols, tile_out) };
    }

    pub(super) fn eval_cm_vector<M: MatrixRows>(
        arr: &ObliviousTreeF32,
        leaf_values: &[f64],
        matrix: &M,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
    ) {
        assert!(std::arch::is_x86_feature_detected!("avx2"));
        assert!((1..=MAX_OBLIVIOUS_DEPTH).contains(&arr.depth));
        assert!(num_outputs >= 2 && tile_out.len().is_multiple_of(num_outputs));
        assert!(leaf_values.len() >= (1usize << arr.depth) * num_outputs);
        let tile_rows = tile_out.len() / num_outputs;
        let cols = collect_cm_cols(arr, matrix, row_start, tile_rows);
        let f: CmVectorFn = match (arr.depth, arr.any_default_right) {
            (1, false) => eval_cm_tile_vector_impl::<1, false>,
            (1, true) => eval_cm_tile_vector_impl::<1, true>,
            (2, false) => eval_cm_tile_vector_impl::<2, false>,
            (2, true) => eval_cm_tile_vector_impl::<2, true>,
            (3, false) => eval_cm_tile_vector_impl::<3, false>,
            (3, true) => eval_cm_tile_vector_impl::<3, true>,
            (4, false) => eval_cm_tile_vector_impl::<4, false>,
            (4, true) => eval_cm_tile_vector_impl::<4, true>,
            (5, false) => eval_cm_tile_vector_impl::<5, false>,
            (5, true) => eval_cm_tile_vector_impl::<5, true>,
            (6, false) => eval_cm_tile_vector_impl::<6, false>,
            (6, true) => eval_cm_tile_vector_impl::<6, true>,
            (7, false) => eval_cm_tile_vector_impl::<7, false>,
            (7, true) => eval_cm_tile_vector_impl::<7, true>,
            (8, false) => eval_cm_tile_vector_impl::<8, false>,
            (8, true) => eval_cm_tile_vector_impl::<8, true>,
            (_, false) => eval_cm_tile_vector_impl::<0, false>,
            (_, true) => eval_cm_tile_vector_impl::<0, true>,
        };
        // SAFETY: Upfront `assert!`s verify AVX2 support, depth, leaf table, and column slices.
        unsafe { f(arr, leaf_values, &cols, tile_out, num_outputs) };
    }

    pub(super) fn eval_cm_multi_channel<M: MatrixRows>(
        arr: &ObliviousTreeF32,
        leaf_values: &[f64],
        matrix: &M,
        row_start: usize,
        tile_out: &mut [f64],
        num_outputs: usize,
        out_idx: usize,
    ) {
        assert!(std::arch::is_x86_feature_detected!("avx2"));
        assert!((1..=MAX_OBLIVIOUS_DEPTH).contains(&arr.depth));
        assert!(
            num_outputs >= 2 && out_idx < num_outputs && tile_out.len().is_multiple_of(num_outputs)
        );
        assert!(leaf_values.len() >= (1usize << arr.depth));
        let tile_rows = tile_out.len() / num_outputs;
        let cols = collect_cm_cols(arr, matrix, row_start, tile_rows);
        if arr.any_default_right {
            // SAFETY: Upfront `assert!`s verify AVX2 support and all bounds.
            unsafe {
                eval_cm_tile_multi_channel_impl::<true>(
                    arr,
                    leaf_values,
                    &cols,
                    tile_out,
                    num_outputs,
                    out_idx,
                );
            }
        } else {
            // SAFETY: Upfront `assert!`s verify AVX2 support and all bounds.
            unsafe {
                eval_cm_tile_multi_channel_impl::<false>(
                    arr,
                    leaf_values,
                    &cols,
                    tile_out,
                    num_outputs,
                    out_idx,
                );
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_rm_leaf_batch_impl<const D: usize, const MIXED_DEF: bool>(
        arrs: &[ObliviousTreeF32; 8],
        batch_len: usize,
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        chunk_leaves: &mut [u32],
        num_trees: usize,
        tree_col_start: usize,
    ) {
        let chunk_rows = chunk_leaves.len() / num_trees;
        let tile_data = &data[row_start * n_cols..(row_start + chunk_rows) * n_cols];
        let tile_ptr = tile_data.as_ptr();
        let stride8 = 8 * n_cols;
        let n = n_cols as i32;
        let row_offsets = _mm256_setr_epi32(0, n, 2 * n, 3 * n, 4 * n, 5 * n, 6 * n, 7 * n);
        let zero = _mm256_setzero_si256();

        let mut lr = 0usize;
        let mut row_off = 0usize;
        while lr + 16 <= chunk_rows {
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_a = unsafe { tile_ptr.add(row_off) };
            // SAFETY: `row_off + 16 * n_cols <= tile_data.len()`.
            let base_b = unsafe { tile_ptr.add(row_off + stride8) };
            let mut cols_a = [zero; 8];
            let mut cols_b = [zero; 8];
            for b in 0..batch_len {
                let (ia, ib) = if D > 0 {
                    // SAFETY: Caller verified `8 * n_cols <= i32::MAX` and `arrs[b].features < n_cols`.
                    unsafe {
                        eval_rm_16_const::<D, MIXED_DEF>(&arrs[b], base_a, base_b, row_offsets)
                    }
                } else if arrs[b].depth == 0 {
                    (zero, zero)
                } else {
                    // SAFETY: Caller verified `8 * n_cols <= i32::MAX` and `arrs[b].features < n_cols`.
                    unsafe { eval_rm_16_dyn::<MIXED_DEF>(&arrs[b], base_a, base_b, row_offsets) }
                };
                cols_a[b] = ia;
                cols_b[b] = ib;
            }
            avx2_array_f32::transpose_u32_8x8(&mut cols_a);
            avx2_array_f32::transpose_u32_8x8(&mut cols_b);
            if batch_len == 8 {
                for (lane, &row_v) in cols_a.iter().enumerate() {
                    let off = (lr + lane) * num_trees + tree_col_start;
                    store_u32x8((&mut chunk_leaves[off..off + 8]).try_into().unwrap(), row_v);
                }
                for (lane, &row_v) in cols_b.iter().enumerate() {
                    let off = (lr + 8 + lane) * num_trees + tree_col_start;
                    store_u32x8((&mut chunk_leaves[off..off + 8]).try_into().unwrap(), row_v);
                }
            } else {
                let mut tmp = [0u32; 8];
                for (lane, &row_v) in cols_a.iter().enumerate() {
                    store_u32x8(&mut tmp, row_v);
                    let off = (lr + lane) * num_trees + tree_col_start;
                    chunk_leaves[off..off + batch_len].copy_from_slice(&tmp[..batch_len]);
                }
                for (lane, &row_v) in cols_b.iter().enumerate() {
                    store_u32x8(&mut tmp, row_v);
                    let off = (lr + 8 + lane) * num_trees + tree_col_start;
                    chunk_leaves[off..off + batch_len].copy_from_slice(&tmp[..batch_len]);
                }
            }
            lr += 16;
            row_off += 16 * n_cols;
        }
        if lr + 8 <= chunk_rows {
            // SAFETY: `row_off + 8 * n_cols <= tile_data.len()`.
            let base = unsafe { tile_ptr.add(row_off) };
            let mut cols = [zero; 8];
            for b in 0..batch_len {
                cols[b] = if D > 0 {
                    // SAFETY: Caller verified bounds.
                    unsafe { eval_rm_8_const::<D, MIXED_DEF>(&arrs[b], base, row_offsets) }
                } else if arrs[b].depth == 0 {
                    zero
                } else {
                    // SAFETY: Caller verified bounds.
                    unsafe { eval_rm_8_dyn::<MIXED_DEF>(&arrs[b], base, row_offsets) }
                };
            }
            avx2_array_f32::transpose_u32_8x8(&mut cols);
            if batch_len == 8 {
                for (lane, &row_v) in cols.iter().enumerate() {
                    let off = (lr + lane) * num_trees + tree_col_start;
                    store_u32x8((&mut chunk_leaves[off..off + 8]).try_into().unwrap(), row_v);
                }
            } else {
                let mut tmp = [0u32; 8];
                for (lane, &row_v) in cols.iter().enumerate() {
                    store_u32x8(&mut tmp, row_v);
                    let off = (lr + lane) * num_trees + tree_col_start;
                    chunk_leaves[off..off + batch_len].copy_from_slice(&tmp[..batch_len]);
                }
            }
            lr += 8;
            row_off += stride8;
        }
        while lr < chunk_rows {
            let row = &tile_data[row_off..row_off + n_cols];
            let off = lr * num_trees + tree_col_start;
            for b in 0..batch_len {
                chunk_leaves[off + b] = if arrs[b].depth == 0 {
                    0
                } else {
                    // SAFETY: Caller verified `arrs[b].features < n_cols`.
                    unsafe { eval_rm_1_scalar::<MIXED_DEF>(&arrs[b], row) }
                };
            }
            lr += 1;
            row_off += n_cols;
        }
    }

    type RmLeafBatchFn =
        unsafe fn(&[ObliviousTreeF32; 8], usize, &[f32], usize, usize, &mut [u32], usize, usize);

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_rm_leaf_batch(
        arrs: &[ObliviousTreeF32; 8],
        batch_len: usize,
        uniform_depth: usize,
        any_default_right: bool,
        data: &[f32],
        n_cols: usize,
        row_start: usize,
        chunk_leaves: &mut [u32],
        num_trees: usize,
        tree_col_start: usize,
    ) {
        assert!(std::arch::is_x86_feature_detected!("avx2"));
        assert!((1..=8).contains(&batch_len));
        assert!(
            num_trees >= 1
                && tree_col_start + batch_len <= num_trees
                && chunk_leaves.len().is_multiple_of(num_trees)
        );
        assert!(n_cols <= (i32::MAX as usize) / 8);
        let chunk_rows = chunk_leaves.len() / num_trees;
        assert!(
            row_start
                .checked_add(chunk_rows)
                .and_then(|end| end.checked_mul(n_cols))
                .is_some_and(|n| n <= data.len())
        );
        for arr in &arrs[..batch_len] {
            assert!(arr.depth <= MAX_OBLIVIOUS_DEPTH);
            if uniform_depth > 0 {
                assert_eq!(arr.depth, uniform_depth);
            }
            for &feat in &arr.features[..arr.depth] {
                assert!((feat as usize) < n_cols);
            }
        }
        let f: RmLeafBatchFn = match (uniform_depth, any_default_right) {
            (1, false) => eval_rm_leaf_batch_impl::<1, false>,
            (1, true) => eval_rm_leaf_batch_impl::<1, true>,
            (2, false) => eval_rm_leaf_batch_impl::<2, false>,
            (2, true) => eval_rm_leaf_batch_impl::<2, true>,
            (3, false) => eval_rm_leaf_batch_impl::<3, false>,
            (3, true) => eval_rm_leaf_batch_impl::<3, true>,
            (4, false) => eval_rm_leaf_batch_impl::<4, false>,
            (4, true) => eval_rm_leaf_batch_impl::<4, true>,
            (5, false) => eval_rm_leaf_batch_impl::<5, false>,
            (5, true) => eval_rm_leaf_batch_impl::<5, true>,
            (6, false) => eval_rm_leaf_batch_impl::<6, false>,
            (6, true) => eval_rm_leaf_batch_impl::<6, true>,
            (7, false) => eval_rm_leaf_batch_impl::<7, false>,
            (7, true) => eval_rm_leaf_batch_impl::<7, true>,
            (8, false) => eval_rm_leaf_batch_impl::<8, false>,
            (8, true) => eval_rm_leaf_batch_impl::<8, true>,
            (_, false) => eval_rm_leaf_batch_impl::<0, false>,
            (_, true) => eval_rm_leaf_batch_impl::<0, true>,
        };
        // SAFETY: Upfront `assert!`s verify AVX2, depths, row bounds, and feature bounds.
        unsafe {
            f(
                arrs,
                batch_len,
                data,
                n_cols,
                row_start,
                chunk_leaves,
                num_trees,
                tree_col_start,
            );
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn eval_cm_leaf_batch_impl<const D: usize, const MIXED_DEF: bool>(
        arrs: &[ObliviousTreeF32; 8],
        cols_batch: &[[&[f32]; MAX_OBLIVIOUS_DEPTH]; 8],
        batch_len: usize,
        chunk_leaves: &mut [u32],
        num_trees: usize,
        tree_col_start: usize,
    ) {
        let chunk_rows = chunk_leaves.len() / num_trees;
        let zero = _mm256_setzero_si256();
        let mut lr = 0usize;
        while lr + 16 <= chunk_rows {
            let mut cols_a = [zero; 8];
            let mut cols_b = [zero; 8];
            for b in 0..batch_len {
                let (ia, ib) = if D > 0 {
                    eval_cm_16_const::<D, MIXED_DEF>(&arrs[b], &cols_batch[b], lr)
                } else if arrs[b].depth == 0 {
                    (zero, zero)
                } else {
                    eval_cm_16_dyn::<MIXED_DEF>(&arrs[b], &cols_batch[b], lr)
                };
                cols_a[b] = ia;
                cols_b[b] = ib;
            }
            avx2_array_f32::transpose_u32_8x8(&mut cols_a);
            avx2_array_f32::transpose_u32_8x8(&mut cols_b);
            if batch_len == 8 {
                for (lane, &row_v) in cols_a.iter().enumerate() {
                    let off = (lr + lane) * num_trees + tree_col_start;
                    store_u32x8((&mut chunk_leaves[off..off + 8]).try_into().unwrap(), row_v);
                }
                for (lane, &row_v) in cols_b.iter().enumerate() {
                    let off = (lr + 8 + lane) * num_trees + tree_col_start;
                    store_u32x8((&mut chunk_leaves[off..off + 8]).try_into().unwrap(), row_v);
                }
            } else {
                let mut tmp = [0u32; 8];
                for (lane, &row_v) in cols_a.iter().enumerate() {
                    store_u32x8(&mut tmp, row_v);
                    let off = (lr + lane) * num_trees + tree_col_start;
                    chunk_leaves[off..off + batch_len].copy_from_slice(&tmp[..batch_len]);
                }
                for (lane, &row_v) in cols_b.iter().enumerate() {
                    store_u32x8(&mut tmp, row_v);
                    let off = (lr + 8 + lane) * num_trees + tree_col_start;
                    chunk_leaves[off..off + batch_len].copy_from_slice(&tmp[..batch_len]);
                }
            }
            lr += 16;
        }
        if lr + 8 <= chunk_rows {
            let mut cols = [zero; 8];
            for b in 0..batch_len {
                cols[b] = if D > 0 {
                    eval_cm_8_const::<D, MIXED_DEF>(&arrs[b], &cols_batch[b], lr)
                } else if arrs[b].depth == 0 {
                    zero
                } else {
                    eval_cm_8_dyn::<MIXED_DEF>(&arrs[b], &cols_batch[b], lr)
                };
            }
            avx2_array_f32::transpose_u32_8x8(&mut cols);
            if batch_len == 8 {
                for (lane, &row_v) in cols.iter().enumerate() {
                    let off = (lr + lane) * num_trees + tree_col_start;
                    store_u32x8((&mut chunk_leaves[off..off + 8]).try_into().unwrap(), row_v);
                }
            } else {
                let mut tmp = [0u32; 8];
                for (lane, &row_v) in cols.iter().enumerate() {
                    store_u32x8(&mut tmp, row_v);
                    let off = (lr + lane) * num_trees + tree_col_start;
                    chunk_leaves[off..off + batch_len].copy_from_slice(&tmp[..batch_len]);
                }
            }
            lr += 8;
        }
        while lr < chunk_rows {
            let off = lr * num_trees + tree_col_start;
            for b in 0..batch_len {
                chunk_leaves[off + b] = if arrs[b].depth == 0 {
                    0
                } else {
                    eval_cm_1_scalar::<MIXED_DEF>(&arrs[b], &cols_batch[b], lr)
                };
            }
            lr += 1;
        }
    }

    type CmLeafBatchFn = unsafe fn(
        &[ObliviousTreeF32; 8],
        &[[&[f32]; MAX_OBLIVIOUS_DEPTH]; 8],
        usize,
        &mut [u32],
        usize,
        usize,
    );

    #[allow(clippy::too_many_arguments)]
    pub(super) fn eval_cm_leaf_batch<M: MatrixRows>(
        arrs: &[ObliviousTreeF32; 8],
        batch_len: usize,
        uniform_depth: usize,
        any_default_right: bool,
        matrix: &M,
        row_start: usize,
        chunk_leaves: &mut [u32],
        num_trees: usize,
        tree_col_start: usize,
    ) {
        assert!(std::arch::is_x86_feature_detected!("avx2"));
        assert!((1..=8).contains(&batch_len));
        assert!(
            num_trees >= 1
                && tree_col_start + batch_len <= num_trees
                && chunk_leaves.len().is_multiple_of(num_trees)
        );
        let chunk_rows = chunk_leaves.len() / num_trees;
        let mut cols_batch: [[&[f32]; MAX_OBLIVIOUS_DEPTH]; 8] = [[&[]; MAX_OBLIVIOUS_DEPTH]; 8];
        for b in 0..batch_len {
            assert!(arrs[b].depth <= MAX_OBLIVIOUS_DEPTH);
            if uniform_depth > 0 {
                assert_eq!(arrs[b].depth, uniform_depth);
            }
            cols_batch[b] = collect_cm_cols(&arrs[b], matrix, row_start, chunk_rows);
        }
        let f: CmLeafBatchFn = match (uniform_depth, any_default_right) {
            (1, false) => eval_cm_leaf_batch_impl::<1, false>,
            (1, true) => eval_cm_leaf_batch_impl::<1, true>,
            (2, false) => eval_cm_leaf_batch_impl::<2, false>,
            (2, true) => eval_cm_leaf_batch_impl::<2, true>,
            (3, false) => eval_cm_leaf_batch_impl::<3, false>,
            (3, true) => eval_cm_leaf_batch_impl::<3, true>,
            (4, false) => eval_cm_leaf_batch_impl::<4, false>,
            (4, true) => eval_cm_leaf_batch_impl::<4, true>,
            (5, false) => eval_cm_leaf_batch_impl::<5, false>,
            (5, true) => eval_cm_leaf_batch_impl::<5, true>,
            (6, false) => eval_cm_leaf_batch_impl::<6, false>,
            (6, true) => eval_cm_leaf_batch_impl::<6, true>,
            (7, false) => eval_cm_leaf_batch_impl::<7, false>,
            (7, true) => eval_cm_leaf_batch_impl::<7, true>,
            (8, false) => eval_cm_leaf_batch_impl::<8, false>,
            (8, true) => eval_cm_leaf_batch_impl::<8, true>,
            (_, false) => eval_cm_leaf_batch_impl::<0, false>,
            (_, true) => eval_cm_leaf_batch_impl::<0, true>,
        };
        // SAFETY: Upfront `assert!`s verify AVX2, depths, and column slice bounds.
        unsafe {
            f(
                arrs,
                &cols_batch,
                batch_len,
                chunk_leaves,
                num_trees,
                tree_col_start,
            );
        }
    }
}

/// Evaluates 8 consecutive rows of a pure-numerical [`ObliviousTree`] on contiguous `f64` column
/// slices (100% safe, auto-vectorizable, zero stride multiplications).
#[inline]
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn eval_oblivious_cm_f64_8(
    splits: &[ObliviousSplit],
    cols: &[&[f64]; MAX_OBLIVIOUS_DEPTH],
    lr: usize,
) -> [u32; 8] {
    let mut idx = [0u32; 8];
    for (lvl, split) in splits.iter().enumerate() {
        let c = &cols[lvl][lr..lr + 8];
        let thresh = split.threshold;
        match (split.is_strict_lt(), !split.default_left()) {
            (false, false) => {
                for lane in 0..8 {
                    idx[lane] = (idx[lane] << 1) | u32::from(c[lane] > thresh);
                }
            }
            (false, true) => {
                for lane in 0..8 {
                    idx[lane] = (idx[lane] << 1) | u32::from(!(c[lane] <= thresh));
                }
            }
            (true, false) => {
                for lane in 0..8 {
                    idx[lane] = (idx[lane] << 1) | u32::from(c[lane] >= thresh);
                }
            }
            (true, true) => {
                for lane in 0..8 {
                    idx[lane] = (idx[lane] << 1) | u32::from(!(c[lane] < thresh));
                }
            }
        }
    }
    idx
}

#[inline]
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn eval_oblivious_cm_f64_1(
    splits: &[ObliviousSplit],
    cols: &[&[f64]; MAX_OBLIVIOUS_DEPTH],
    lr: usize,
) -> u32 {
    let mut idx = 0u32;
    for (lvl, split) in splits.iter().enumerate() {
        let v = cols[lvl][lr];
        let thresh = split.threshold;
        let go_right = match (split.is_strict_lt(), !split.default_left()) {
            (false, false) => v > thresh,
            (false, true) => !(v <= thresh),
            (true, false) => v >= thresh,
            (true, true) => !(v < thresh),
        };
        idx = (idx << 1) | u32::from(go_right);
    }
    idx
}

/// Evaluates 8 rows of a validated pure-numerical [`ObliviousTree`] in branchless lockstep.
///
/// # Safety
/// Caller guarantees every `split.feature < matrix.feature_cols()`.
#[allow(unsafe_code, clippy::neg_cmp_op_on_partial_ord)]
#[inline]
unsafe fn eval_oblivious_fast_8<R: FastRowHandle>(
    splits: &[ObliviousSplit],
    rows: [R; 8],
) -> [u32; 8] {
    let mut idx = [0u32; 8];
    for split in splits {
        let feat = split.feature as usize;
        let thresh = split.threshold;
        match (split.is_strict_lt(), !split.default_left()) {
            (false, false) => {
                for lane in 0..8 {
                    // SAFETY: Caller guarantees `feat < matrix.feature_cols()`.
                    let v = unsafe { rows[lane].feature_f64_unchecked(feat) };
                    idx[lane] = (idx[lane] << 1) | u32::from(v > thresh);
                }
            }
            (false, true) => {
                for lane in 0..8 {
                    // SAFETY: Caller guarantees `feat < matrix.feature_cols()`.
                    let v = unsafe { rows[lane].feature_f64_unchecked(feat) };
                    idx[lane] = (idx[lane] << 1) | u32::from(!(v <= thresh));
                }
            }
            (true, false) => {
                for lane in 0..8 {
                    // SAFETY: Caller guarantees `feat < matrix.feature_cols()`.
                    let v = unsafe { rows[lane].feature_f64_unchecked(feat) };
                    idx[lane] = (idx[lane] << 1) | u32::from(v >= thresh);
                }
            }
            (true, true) => {
                for lane in 0..8 {
                    // SAFETY: Caller guarantees `feat < matrix.feature_cols()`.
                    let v = unsafe { rows[lane].feature_f64_unchecked(feat) };
                    idx[lane] = (idx[lane] << 1) | u32::from(!(v < thresh));
                }
            }
        }
    }
    idx
}

/// Evaluates 4 rows of a validated pure-numerical [`ObliviousTree`] in branchless lockstep.
///
/// # Safety
/// Caller guarantees every `split.feature < matrix.feature_cols()`.
#[allow(unsafe_code, clippy::neg_cmp_op_on_partial_ord)]
#[inline]
unsafe fn eval_oblivious_fast_4<R: FastRowHandle>(
    splits: &[ObliviousSplit],
    rows: [R; 4],
) -> [u32; 4] {
    let mut idx = [0u32; 4];
    for split in splits {
        let feat = split.feature as usize;
        let thresh = split.threshold;
        match (split.is_strict_lt(), !split.default_left()) {
            (false, false) => {
                for lane in 0..4 {
                    // SAFETY: Caller guarantees `feat < matrix.feature_cols()`.
                    let v = unsafe { rows[lane].feature_f64_unchecked(feat) };
                    idx[lane] = (idx[lane] << 1) | u32::from(v > thresh);
                }
            }
            (false, true) => {
                for lane in 0..4 {
                    // SAFETY: Caller guarantees `feat < matrix.feature_cols()`.
                    let v = unsafe { rows[lane].feature_f64_unchecked(feat) };
                    idx[lane] = (idx[lane] << 1) | u32::from(!(v <= thresh));
                }
            }
            (true, false) => {
                for lane in 0..4 {
                    // SAFETY: Caller guarantees `feat < matrix.feature_cols()`.
                    let v = unsafe { rows[lane].feature_f64_unchecked(feat) };
                    idx[lane] = (idx[lane] << 1) | u32::from(v >= thresh);
                }
            }
            (true, true) => {
                for lane in 0..4 {
                    // SAFETY: Caller guarantees `feat < matrix.feature_cols()`.
                    let v = unsafe { rows[lane].feature_f64_unchecked(feat) };
                    idx[lane] = (idx[lane] << 1) | u32::from(!(v < thresh));
                }
            }
        }
    }
    idx
}

/// Evaluates one validated pure-numerical [`ObliviousTree`] across a tile (portable path for
/// `f64`, `Csr`, non-AVX2 targets, and wide `RowMajor<f32>`), dispatching automatically into
/// contiguous `ColMajor<f64>` column streaming or 8-row lockstep [`FastRowHandle`] traversal.
#[allow(unsafe_code, clippy::too_many_arguments)]
pub(super) fn eval_oblivious_tree_tile_portable<M: MatrixRows>(
    tree: &ObliviousTree,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
) {
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 {
        return;
    }
    let leaf_values = tree.leaf_values();
    let is_vector = tree.leaf_vector_dim() > 1;
    let splits = tree.splits();
    if splits.is_empty() {
        if num_outputs == 1 {
            let v = leaf_values[0];
            for dst in tile_out.iter_mut() {
                *dst += v;
            }
        } else if is_vector {
            for row_out in tile_out.chunks_exact_mut(num_outputs) {
                acc_shared_probs_1(row_out, 0, leaf_values, num_outputs);
            }
        } else {
            let v = leaf_values[0];
            for row_out in tile_out.chunks_exact_mut(num_outputs) {
                row_out[out_idx] += v;
            }
        }
        return;
    }

    assert!(
        row_start
            .checked_add(tile_rows)
            .is_some_and(|end| end <= matrix.n_rows()),
        "validated oblivious tile row bounds violated"
    );
    assert!(
        tree.n_features() <= matrix.feature_cols(),
        "validated oblivious tile feature bounds violated"
    );

    if matrix.col_major_f64_col(0).is_some() {
        let mut cols: [&[f64]; MAX_OBLIVIOUS_DEPTH] = [&[]; MAX_OBLIVIOUS_DEPTH];
        for (lvl, split) in splits.iter().enumerate() {
            let full = matrix
                .col_major_f64_col(split.feature as usize)
                .expect("validated ColMajor<f64> column missing");
            cols[lvl] = &full[row_start..row_start + tile_rows];
        }
        let mut lr = 0usize;
        while lr + 8 <= tile_rows {
            let lids = eval_oblivious_cm_f64_8(splits, &cols, lr);
            if num_outputs == 1 {
                for (lane, &lid) in lids.iter().enumerate() {
                    tile_out[lr + lane] += leaf_values[lid as usize];
                }
            } else if is_vector {
                acc_shared_probs_8(
                    &mut tile_out[lr * num_outputs..(lr + 8) * num_outputs],
                    &lids,
                    leaf_values,
                    num_outputs,
                );
            } else {
                for (lane, &lid) in lids.iter().enumerate() {
                    tile_out[(lr + lane) * num_outputs + out_idx] += leaf_values[lid as usize];
                }
            }
            lr += 8;
        }
        while lr < tile_rows {
            let lid = eval_oblivious_cm_f64_1(splits, &cols, lr);
            if num_outputs == 1 {
                tile_out[lr] += leaf_values[lid as usize];
            } else if is_vector {
                acc_shared_probs_1(
                    &mut tile_out[lr * num_outputs..(lr + 1) * num_outputs],
                    lid,
                    leaf_values,
                    num_outputs,
                );
            } else {
                tile_out[lr * num_outputs + out_idx] += leaf_values[lid as usize];
            }
            lr += 1;
        }
        return;
    }

    let mut lr = 0usize;
    while lr + 8 <= tile_rows {
        // SAFETY: Upfront `assert!` proves `row_start + lr + 8 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows8(row_start + lr) };
        // SAFETY: Upfront `assert!` proves `tree.n_features() <= matrix.feature_cols()`.
        let lids = unsafe { eval_oblivious_fast_8(splits, rows) };
        if num_outputs == 1 {
            for (lane, &lid) in lids.iter().enumerate() {
                tile_out[lr + lane] += leaf_values[lid as usize];
            }
        } else if is_vector {
            acc_shared_probs_8(
                &mut tile_out[lr * num_outputs..(lr + 8) * num_outputs],
                &lids,
                leaf_values,
                num_outputs,
            );
        } else {
            for (lane, &lid) in lids.iter().enumerate() {
                tile_out[(lr + lane) * num_outputs + out_idx] += leaf_values[lid as usize];
            }
        }
        lr += 8;
    }
    if lr + 4 <= tile_rows {
        // SAFETY: Upfront `assert!` proves `row_start + lr + 4 <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows4(row_start + lr) };
        // SAFETY: Upfront `assert!` proves `tree.n_features() <= matrix.feature_cols()`.
        let lids = unsafe { eval_oblivious_fast_4(splits, rows) };
        if num_outputs == 1 {
            for (lane, &lid) in lids.iter().enumerate() {
                tile_out[lr + lane] += leaf_values[lid as usize];
            }
        } else if is_vector {
            for (lane, &lid) in lids.iter().enumerate() {
                acc_shared_probs_1(
                    &mut tile_out[(lr + lane) * num_outputs..(lr + lane + 1) * num_outputs],
                    lid,
                    leaf_values,
                    num_outputs,
                );
            }
        } else {
            for (lane, &lid) in lids.iter().enumerate() {
                tile_out[(lr + lane) * num_outputs + out_idx] += leaf_values[lid as usize];
            }
        }
        lr += 4;
    }
    while lr < tile_rows {
        let lid = eval_oblivious_numerical_leaf_1(tree, matrix.row(row_start + lr));
        if num_outputs == 1 {
            tile_out[lr] += leaf_values[lid as usize];
        } else if is_vector {
            acc_shared_probs_1(
                &mut tile_out[lr * num_outputs..(lr + 1) * num_outputs],
                lid,
                leaf_values,
                num_outputs,
            );
        } else {
            tile_out[lr * num_outputs + out_idx] += leaf_values[lid as usize];
        }
        lr += 1;
    }
}

/// Evaluates a single validated pure-numerical [`ObliviousTree`] across a tile, choosing AVX2
/// `f32` (`RowMajor` or direct `ColMajor`) when available and falling back to the portable kernel.
#[allow(clippy::too_many_arguments)]
fn eval_oblivious_tree_tile_auto<M: MatrixRows>(
    tree: &ObliviousTree,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    out_idx: usize,
    simd_mode: PredictSimdMode,
) {
    let tile_rows = tile_out.len() / num_outputs;
    if tree.depth() == 0 || tile_rows < 8 {
        eval_oblivious_tree_tile_portable(tree, matrix, row_start, tile_out, num_outputs, out_idx);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if simd_mode.has_avx512() {
        assert!(is_avx512_available());
        if let Some((data, n_cols)) = matrix.row_major_f32()
            && n_cols <= predict_avx512::AVX512_MAX_GATHER_COLS
        {
            let mut arr = ObliviousTreeF32::empty();
            arr.load_from_oblivious(tree);
            if num_outputs == 1 {
                predict_avx512::eval_oblivious_rm_scalar(
                    &arr,
                    tree.leaf_values(),
                    data,
                    n_cols,
                    row_start,
                    tile_out,
                );
            } else if tree.leaf_vector_dim() > 1 {
                predict_avx512::eval_oblivious_rm_vector(
                    &arr,
                    tree.leaf_values(),
                    data,
                    n_cols,
                    row_start,
                    tile_out,
                    num_outputs,
                );
            } else {
                predict_avx512::eval_oblivious_rm_multi_channel(
                    &arr,
                    tree.leaf_values(),
                    data,
                    n_cols,
                    row_start,
                    tile_out,
                    num_outputs,
                    out_idx,
                );
            }
            return;
        }
        if matrix.col_major_f32_col(0).is_some() {
            let mut arr = ObliviousTreeF32::empty();
            arr.load_from_oblivious(tree);
            if num_outputs == 1 {
                predict_avx512::eval_oblivious_cm_scalar(
                    &arr,
                    tree.leaf_values(),
                    matrix,
                    row_start,
                    tile_out,
                );
            } else if tree.leaf_vector_dim() > 1 {
                predict_avx512::eval_oblivious_cm_vector(
                    &arr,
                    tree.leaf_values(),
                    matrix,
                    row_start,
                    tile_out,
                    num_outputs,
                );
            } else {
                predict_avx512::eval_oblivious_cm_multi_channel(
                    &arr,
                    tree.leaf_values(),
                    matrix,
                    row_start,
                    tile_out,
                    num_outputs,
                    out_idx,
                );
            }
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    if simd_mode.has_avx2() {
        if let Some((data, n_cols)) = matrix.row_major_f32()
            && n_cols <= (i32::MAX as usize) / 8
        {
            let mut arr = ObliviousTreeF32::empty();
            arr.load_from_oblivious(tree);
            if num_outputs == 1 {
                avx2_oblivious_f32::eval_rm_scalar(
                    &arr,
                    tree.leaf_values(),
                    data,
                    n_cols,
                    row_start,
                    tile_out,
                );
            } else if tree.leaf_vector_dim() > 1 {
                avx2_oblivious_f32::eval_rm_vector(
                    &arr,
                    tree.leaf_values(),
                    data,
                    n_cols,
                    row_start,
                    tile_out,
                    num_outputs,
                );
            } else {
                avx2_oblivious_f32::eval_rm_multi_channel(
                    &arr,
                    tree.leaf_values(),
                    data,
                    n_cols,
                    row_start,
                    tile_out,
                    num_outputs,
                    out_idx,
                );
            }
            return;
        }
        if matrix.col_major_f32_col(0).is_some() {
            let mut arr = ObliviousTreeF32::empty();
            arr.load_from_oblivious(tree);
            if num_outputs == 1 {
                avx2_oblivious_f32::eval_cm_scalar(
                    &arr,
                    tree.leaf_values(),
                    matrix,
                    row_start,
                    tile_out,
                );
            } else if tree.leaf_vector_dim() > 1 {
                avx2_oblivious_f32::eval_cm_vector(
                    &arr,
                    tree.leaf_values(),
                    matrix,
                    row_start,
                    tile_out,
                    num_outputs,
                );
            } else {
                avx2_oblivious_f32::eval_cm_multi_channel(
                    &arr,
                    tree.leaf_values(),
                    matrix,
                    row_start,
                    tile_out,
                    num_outputs,
                    out_idx,
                );
            }
            return;
        }
    }
    eval_oblivious_tree_tile_portable(tree, matrix, row_start, tile_out, num_outputs, out_idx);
}

#[inline(always)]
pub(super) fn oblivious_tree_active_bytes(tree: &ObliviousTree, desc_bytes: usize) -> usize {
    desc_bytes.saturating_add(
        tree.leaf_values()
            .len()
            .saturating_mul(core::mem::size_of::<f64>()),
    )
}

/// Zero-allocation L1d stack `RowMajor<f32> -> ColMajor<f32>` transpose evaluator for narrow
/// pure-numerical [`ObliviousTree`] ensembles (`tile_rows >= 32`, `1 <= n_cols <= 64`,
/// `sum_t depth(t) >= 2 * n_cols`), eliminating all `RowMajor` feature gathers while preserving
/// exact ascending tree accumulation order (`0`-ULP bit-identical to `RowMajor` & `ColMajor`).
///
/// Kept `#[inline(never)]` so micro-batch callers (`B < 32`) pay zero stack-probe overhead.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_tile_oblivious_rm_transposed_f32(
    trees: &[ObliviousTree],
    leaf_vector_dim: u32,
    post_transform: PostTransform,
    raw_margin: bool,
    data: &[f32],
    n_cols: usize,
    row_start: usize,
    tile_out: &mut [f64],
    num_outputs: usize,
    simd_mode: PredictSimdMode,
) {
    let tile_rows = tile_out.len() / num_outputs;
    let is_vector = leaf_vector_dim > 1;
    let use_avx512 = simd_mode.has_avx512();
    if use_avx512 {
        assert!(is_avx512_available());
    }

    let cached_count = trees.len().min(OBLIVIOUS_TRANSPOSE_ARR_CACHE);
    let mut cached_arrs = [ObliviousTreeF32::empty(); OBLIVIOUS_TRANSPOSE_ARR_CACHE];
    for (t, tree) in trees.iter().take(cached_count).enumerate() {
        if tree.depth() > 0 {
            cached_arrs[t].load_from_oblivious(tree);
        }
    }
    let mut overflow_arr = ObliviousTreeF32::empty();
    let mut cm_buf = [0.0f32; OBLIVIOUS_RM_TRANSPOSE_BUF_LEN];

    let mut sub_off = 0usize;
    while sub_off < tile_rows {
        let sub_len = (tile_rows - sub_off).min(OBLIVIOUS_RM_TRANSPOSE_ROWS);
        let src_start = (row_start + sub_off) * n_cols;
        let src_slice = &data[src_start..src_start + sub_len * n_cols];
        let sub_out = &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs];

        if sub_len < 8 {
            let tail_src = RowMajorSource {
                data: src_slice,
                n_rows: sub_len,
                n_cols,
            };
            for (t, tree) in trees.iter().enumerate() {
                eval_oblivious_tree_tile_portable(
                    tree,
                    &tail_src,
                    0,
                    sub_out,
                    num_outputs,
                    t % num_outputs,
                );
            }
        } else {
            let cm_slice = &mut cm_buf[..sub_len * n_cols];
            let src_mat = linearspan_core::MatRef::from_row_major_slice(src_slice, sub_len, n_cols)
                .expect("validated oblivious RM sub-tile shape");
            let dst_mat =
                linearspan_core::MatMut::from_col_major_slice_mut(cm_slice, sub_len, n_cols)
                    .expect("validated oblivious CM stack buffer shape");
            linearspan_blas::transpose_tile_row_to_col(src_mat, dst_mat)
                .expect("validated oblivious RM->CM stack tile transpose");
            let cm_src = ColMajorContigSource {
                data: cm_slice,
                n_rows: sub_len,
                n_cols,
            };
            for (t, tree) in trees.iter().enumerate() {
                if tree.depth() == 0 {
                    eval_oblivious_tree_tile_portable(
                        tree,
                        &cm_src,
                        0,
                        sub_out,
                        num_outputs,
                        t % num_outputs,
                    );
                    continue;
                }
                let arr_ref: &ObliviousTreeF32 = if t < cached_count {
                    &cached_arrs[t]
                } else {
                    overflow_arr.load_from_oblivious(tree);
                    &overflow_arr
                };
                let lv = tree.leaf_values();
                if use_avx512 {
                    if num_outputs == 1 {
                        predict_avx512::eval_oblivious_cm_scalar(arr_ref, lv, &cm_src, 0, sub_out);
                    } else if is_vector {
                        predict_avx512::eval_oblivious_cm_vector(
                            arr_ref,
                            lv,
                            &cm_src,
                            0,
                            sub_out,
                            num_outputs,
                        );
                    } else {
                        predict_avx512::eval_oblivious_cm_multi_channel(
                            arr_ref,
                            lv,
                            &cm_src,
                            0,
                            sub_out,
                            num_outputs,
                            t % num_outputs,
                        );
                    }
                } else if num_outputs == 1 {
                    avx2_oblivious_f32::eval_cm_scalar(arr_ref, lv, &cm_src, 0, sub_out);
                } else if is_vector {
                    avx2_oblivious_f32::eval_cm_vector(
                        arr_ref,
                        lv,
                        &cm_src,
                        0,
                        sub_out,
                        num_outputs,
                    );
                } else {
                    avx2_oblivious_f32::eval_cm_multi_channel(
                        arr_ref,
                        lv,
                        &cm_src,
                        0,
                        sub_out,
                        num_outputs,
                        t % num_outputs,
                    );
                }
            }
        }

        if !raw_margin {
            if num_outputs == 1 {
                apply_post_transform_scalar(post_transform, sub_out);
            } else {
                for row_slice in sub_out.chunks_exact_mut(num_outputs) {
                    apply_post_transform_row(post_transform, row_slice);
                }
            }
        }
        sub_off += sub_len;
    }
}

/// Cache-tiled 2D L1d batch evaluation for a pure-numerical [`ObliviousTree`] slice (supporting
/// scalar `K == 1`, classic multi-output `K >= 2, leaf_vector_dim == 1`, and vector-leaf
/// `K >= 2, leaf_vector_dim == K`).
#[allow(clippy::too_many_arguments)]
fn eval_tile_oblivious_numerical<M: MatrixRows>(
    trees: &[ObliviousTree],
    leaf_vector_dim: u32,
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    simd_mode: PredictSimdMode,
) {
    let num_outputs = base_scores.len();
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 {
        return;
    }
    if num_outputs == 1 {
        tile_out.fill(base_scores[0]);
    } else {
        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
            row_slice.copy_from_slice(base_scores);
        }
    }
    let is_vector = leaf_vector_dim > 1;

    #[cfg(target_arch = "x86_64")]
    if tile_rows >= 8 {
        if simd_mode.has_avx2()
            && let Some((data, n_cols)) = matrix.row_major_f32()
            && tile_rows >= 32
            && n_cols > 0
            && n_cols <= COL_MAJOR_TILE_MAX_COLS
        {
            let total_levels: usize = trees.iter().map(ObliviousTree::depth).sum();
            if total_levels >= 2 * n_cols {
                eval_tile_oblivious_rm_transposed_f32(
                    trees,
                    leaf_vector_dim,
                    post_transform,
                    raw_margin,
                    data,
                    n_cols,
                    row_start,
                    tile_out,
                    num_outputs,
                    simd_mode,
                );
                return;
            }
        }

        if simd_mode.has_avx512()
            && predict_avx512::eval_tile_oblivious_avx512(
                trees,
                leaf_vector_dim,
                post_transform,
                raw_margin,
                matrix,
                row_start,
                tile_out,
                num_outputs,
            )
        {
            return;
        }

        if simd_mode.has_avx2() {
            if let Some((data, n_cols)) = matrix.row_major_f32()
                && n_cols <= (i32::MAX as usize) / 8
            {
                let sub_tile = avx2_f32_l1d_sub_tile(n_cols, num_outputs);
                let mut batch_arrs = [ObliviousTreeF32::empty(); OBLIVIOUS_AVX2_TREE_BATCH];
                let mut batch_idx = [0usize; OBLIVIOUS_AVX2_TREE_BATCH];
                let mut t_idx = 0usize;
                while t_idx < trees.len() {
                    if trees[t_idx].depth() == 0 {
                        eval_oblivious_tree_tile_portable(
                            &trees[t_idx],
                            matrix,
                            row_start,
                            tile_out,
                            num_outputs,
                            t_idx % num_outputs,
                        );
                        t_idx += 1;
                        continue;
                    }
                    let mut batch_len = 0usize;
                    let mut batch_bytes = 0usize;
                    while batch_len < OBLIVIOUS_AVX2_TREE_BATCH && t_idx + batch_len < trees.len() {
                        let t = t_idx + batch_len;
                        let tree = &trees[t];
                        if tree.depth() == 0 {
                            break;
                        }
                        let next_bytes = oblivious_tree_active_bytes(
                            tree,
                            core::mem::size_of::<ObliviousTreeF32>(),
                        );
                        if batch_len > 0
                            && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                        {
                            break;
                        }
                        batch_arrs[batch_len].load_from_oblivious(tree);
                        batch_idx[batch_len] = t;
                        batch_bytes = batch_bytes.saturating_add(next_bytes);
                        batch_len += 1;
                    }
                    if batch_len == 1 || tile_rows <= sub_tile {
                        for b in 0..batch_len {
                            let t = batch_idx[b];
                            let lv = trees[t].leaf_values();
                            if num_outputs == 1 {
                                avx2_oblivious_f32::eval_rm_scalar(
                                    &batch_arrs[b],
                                    lv,
                                    data,
                                    n_cols,
                                    row_start,
                                    tile_out,
                                );
                            } else if is_vector {
                                avx2_oblivious_f32::eval_rm_vector(
                                    &batch_arrs[b],
                                    lv,
                                    data,
                                    n_cols,
                                    row_start,
                                    tile_out,
                                    num_outputs,
                                );
                            } else {
                                avx2_oblivious_f32::eval_rm_multi_channel(
                                    &batch_arrs[b],
                                    lv,
                                    data,
                                    n_cols,
                                    row_start,
                                    tile_out,
                                    num_outputs,
                                    t % num_outputs,
                                );
                            }
                        }
                    } else {
                        let mut sub_off = 0usize;
                        while sub_off < tile_rows {
                            let sub_len = (tile_rows - sub_off).min(sub_tile);
                            let sub_out = &mut tile_out
                                [sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                            for b in 0..batch_len {
                                let t = batch_idx[b];
                                let lv = trees[t].leaf_values();
                                if num_outputs == 1 {
                                    avx2_oblivious_f32::eval_rm_scalar(
                                        &batch_arrs[b],
                                        lv,
                                        data,
                                        n_cols,
                                        row_start + sub_off,
                                        sub_out,
                                    );
                                } else if is_vector {
                                    avx2_oblivious_f32::eval_rm_vector(
                                        &batch_arrs[b],
                                        lv,
                                        data,
                                        n_cols,
                                        row_start + sub_off,
                                        sub_out,
                                        num_outputs,
                                    );
                                } else {
                                    avx2_oblivious_f32::eval_rm_multi_channel(
                                        &batch_arrs[b],
                                        lv,
                                        data,
                                        n_cols,
                                        row_start + sub_off,
                                        sub_out,
                                        num_outputs,
                                        t % num_outputs,
                                    );
                                }
                            }
                            sub_off += sub_len;
                        }
                    }
                    t_idx += batch_len;
                }
                if !raw_margin {
                    if num_outputs == 1 {
                        apply_post_transform_scalar(post_transform, tile_out);
                    } else {
                        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
                            apply_post_transform_row(post_transform, row_slice);
                        }
                    }
                }
                return;
            }

            if matrix.col_major_f32_col(0).is_some() {
                let sub_tile = oblivious_col_major_f32_l1d_sub_tile(num_outputs);
                let mut batch_arrs = [ObliviousTreeF32::empty(); OBLIVIOUS_AVX2_TREE_BATCH];
                let mut batch_idx = [0usize; OBLIVIOUS_AVX2_TREE_BATCH];
                let mut t_idx = 0usize;
                while t_idx < trees.len() {
                    if trees[t_idx].depth() == 0 {
                        eval_oblivious_tree_tile_portable(
                            &trees[t_idx],
                            matrix,
                            row_start,
                            tile_out,
                            num_outputs,
                            t_idx % num_outputs,
                        );
                        t_idx += 1;
                        continue;
                    }
                    let mut batch_len = 0usize;
                    let mut batch_bytes = 0usize;
                    while batch_len < OBLIVIOUS_AVX2_TREE_BATCH && t_idx + batch_len < trees.len() {
                        let t = t_idx + batch_len;
                        let tree = &trees[t];
                        if tree.depth() == 0 {
                            break;
                        }
                        let next_bytes = oblivious_tree_active_bytes(
                            tree,
                            core::mem::size_of::<ObliviousTreeF32>(),
                        );
                        if batch_len > 0
                            && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                        {
                            break;
                        }
                        batch_arrs[batch_len].load_from_oblivious(tree);
                        batch_idx[batch_len] = t;
                        batch_bytes = batch_bytes.saturating_add(next_bytes);
                        batch_len += 1;
                    }
                    if batch_len == 1 || tile_rows <= sub_tile {
                        for b in 0..batch_len {
                            let t = batch_idx[b];
                            let lv = trees[t].leaf_values();
                            if num_outputs == 1 {
                                avx2_oblivious_f32::eval_cm_scalar(
                                    &batch_arrs[b],
                                    lv,
                                    matrix,
                                    row_start,
                                    tile_out,
                                );
                            } else if is_vector {
                                avx2_oblivious_f32::eval_cm_vector(
                                    &batch_arrs[b],
                                    lv,
                                    matrix,
                                    row_start,
                                    tile_out,
                                    num_outputs,
                                );
                            } else {
                                avx2_oblivious_f32::eval_cm_multi_channel(
                                    &batch_arrs[b],
                                    lv,
                                    matrix,
                                    row_start,
                                    tile_out,
                                    num_outputs,
                                    t % num_outputs,
                                );
                            }
                        }
                    } else {
                        let mut sub_off = 0usize;
                        while sub_off < tile_rows {
                            let sub_len = (tile_rows - sub_off).min(sub_tile);
                            let sub_out = &mut tile_out
                                [sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                            for b in 0..batch_len {
                                let t = batch_idx[b];
                                let lv = trees[t].leaf_values();
                                if num_outputs == 1 {
                                    avx2_oblivious_f32::eval_cm_scalar(
                                        &batch_arrs[b],
                                        lv,
                                        matrix,
                                        row_start + sub_off,
                                        sub_out,
                                    );
                                } else if is_vector {
                                    avx2_oblivious_f32::eval_cm_vector(
                                        &batch_arrs[b],
                                        lv,
                                        matrix,
                                        row_start + sub_off,
                                        sub_out,
                                        num_outputs,
                                    );
                                } else {
                                    avx2_oblivious_f32::eval_cm_multi_channel(
                                        &batch_arrs[b],
                                        lv,
                                        matrix,
                                        row_start + sub_off,
                                        sub_out,
                                        num_outputs,
                                        t % num_outputs,
                                    );
                                }
                            }
                            sub_off += sub_len;
                        }
                    }
                    t_idx += batch_len;
                }
                if !raw_margin {
                    if num_outputs == 1 {
                        apply_post_transform_scalar(post_transform, tile_out);
                    } else {
                        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
                            apply_post_transform_row(post_transform, row_slice);
                        }
                    }
                }
                return;
            }
        }
    }

    // Portable general path (`f64`, `Csr`, non-AVX2): 2D sub-tiled tree batching to keep row
    // features & outputs L1d-resident across batches of up to `GENERAL_TREE_BATCH` trees.
    let gen_sub_tile = general_l1d_sub_tile(matrix.feature_cols(), num_outputs);
    if trees.len() >= 2 && tile_rows > gen_sub_tile {
        let mut t_idx = 0usize;
        while t_idx < trees.len() {
            let mut batch_len = 0usize;
            let mut batch_bytes = 0usize;
            while batch_len < GENERAL_TREE_BATCH && t_idx + batch_len < trees.len() {
                let tree = &trees[t_idx + batch_len];
                let next_bytes = oblivious_tree_active_bytes(
                    tree,
                    tree.depth()
                        .saturating_mul(core::mem::size_of::<ObliviousSplit>()),
                );
                if batch_len > 0
                    && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                {
                    break;
                }
                batch_bytes = batch_bytes.saturating_add(next_bytes);
                batch_len += 1;
            }
            if batch_len == 1 {
                eval_oblivious_tree_tile_portable(
                    &trees[t_idx],
                    matrix,
                    row_start,
                    tile_out,
                    num_outputs,
                    t_idx % num_outputs,
                );
            } else {
                let mut sub_off = 0usize;
                while sub_off < tile_rows {
                    let sub_len = (tile_rows - sub_off).min(gen_sub_tile);
                    let sub_out =
                        &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                    for b in 0..batch_len {
                        let t = t_idx + b;
                        eval_oblivious_tree_tile_portable(
                            &trees[t],
                            matrix,
                            row_start + sub_off,
                            sub_out,
                            num_outputs,
                            t % num_outputs,
                        );
                    }
                    sub_off += sub_len;
                }
            }
            t_idx += batch_len;
        }
    } else {
        for (t, tree) in trees.iter().enumerate() {
            eval_oblivious_tree_tile_portable(
                tree,
                matrix,
                row_start,
                tile_out,
                num_outputs,
                t % num_outputs,
            );
        }
    }

    if !raw_margin {
        if num_outputs == 1 {
            apply_post_transform_scalar(post_transform, tile_out);
        } else {
            for row_slice in tile_out.chunks_exact_mut(num_outputs) {
                apply_post_transform_row(post_transform, row_slice);
            }
        }
    }
}

/// Evaluates an [`ObliviousTree`] slice containing at least one categorical or `ZERO_AS_MISSING`
/// split across a tile with deterministic earliest-row error reporting.
#[allow(clippy::too_many_arguments)]
fn eval_tile_oblivious_categorical<M: MatrixRows>(
    trees: &[ObliviousTree],
    leaf_vector_dim: u32,
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    matrix: &M,
    tile_row_start: usize,
    global_row_start: usize,
    tile_out: &mut [f64],
    earliest_err_row: &AtomicUsize,
    simd_mode: PredictSimdMode,
) {
    let num_outputs = base_scores.len();
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 || global_row_start >= earliest_err_row.load(Ordering::Relaxed) {
        return;
    }
    let is_vector = leaf_vector_dim > 1;
    for row_slice in tile_out.chunks_exact_mut(num_outputs) {
        row_slice.copy_from_slice(base_scores);
    }

    let mut active_rows = tile_rows;
    for (tree_idx, tree) in trees.iter().enumerate() {
        let global_err = earliest_err_row.load(Ordering::Relaxed);
        if global_err != usize::MAX {
            if global_row_start >= global_err {
                return;
            }
            let cap = global_err - global_row_start;
            if cap < active_rows {
                active_rows = cap;
            }
            if active_rows == 0 {
                return;
            }
        }

        let out_idx = tree_idx % num_outputs;
        if tree.is_fast_numerical() {
            if global_err != usize::MAX {
                continue;
            }
            eval_oblivious_tree_tile_auto(
                tree,
                matrix,
                tile_row_start,
                &mut tile_out[..active_rows * num_outputs],
                num_outputs,
                out_idx,
                simd_mode,
            );
        } else {
            let lv = tree.leaf_values();
            for lr in 0..active_rows {
                let gr = global_row_start + lr;
                if gr >= earliest_err_row.load(Ordering::Relaxed) {
                    active_rows = lr;
                    break;
                }
                match eval_oblivious_general_leaf(tree, matrix.row(tile_row_start + lr)) {
                    Ok(lid) => {
                        if num_outputs == 1 {
                            tile_out[lr] += lv[lid as usize];
                        } else if is_vector {
                            acc_shared_probs_1(
                                &mut tile_out[lr * num_outputs..(lr + 1) * num_outputs],
                                lid,
                                lv,
                                num_outputs,
                            );
                        } else {
                            tile_out[lr * num_outputs + out_idx] += lv[lid as usize];
                        }
                    }
                    Err(_) => {
                        earliest_err_row.fetch_min(gr, Ordering::Relaxed);
                        active_rows = lr;
                        break;
                    }
                }
            }
            if active_rows == 0 {
                return;
            }
        }
    }

    if active_rows == tile_rows
        && !raw_margin
        && earliest_err_row.load(Ordering::Relaxed) == usize::MAX
    {
        if num_outputs == 1 {
            apply_post_transform_scalar(post_transform, tile_out);
        } else {
            for row_slice in tile_out.chunks_exact_mut(num_outputs) {
                apply_post_transform_row(post_transform, row_slice);
            }
        }
    }
}

/// Evaluates a native vector-leaf (`leaf_vector_dim == num_outputs >= 2`) pure-numerical
/// [`FlatTree`] slice across a tile via pointer-only traversal.
#[allow(unsafe_code, clippy::too_many_arguments)]
fn eval_tile_vector_flat_numerical_pointer_only<M: MatrixRows>(
    trees: &[FlatTree],
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
) {
    let num_outputs = base_scores.len();
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 {
        return;
    }
    for row_slice in tile_out.chunks_exact_mut(num_outputs) {
        row_slice.copy_from_slice(base_scores);
    }
    assert!(
        row_start
            .checked_add(tile_rows)
            .is_some_and(|end| end <= matrix.n_rows()),
        "validated numerical vector-flat tile row bounds violated"
    );

    for tree in trees {
        let tree_probs = tree
            .leaf_values()
            .expect("vector-leaf FlatTree must carry leaf_values slab");
        if tree.max_depth() == 0 {
            let lid = tree.nodes()[0].right_child_or_leaf_id;
            for row_out in tile_out.chunks_exact_mut(num_outputs) {
                acc_shared_probs_1(row_out, lid, tree_probs, num_outputs);
            }
        } else {
            assert!(
                tree.n_features() <= matrix.feature_cols(),
                "validated numerical vector-flat tile feature bounds violated"
            );
            // SAFETY: Upfront `assert!`s prove row/feature bounds and `tree` is fast-numerical.
            unsafe {
                eval_pointer_tree_tile_shared_auto(
                    tree,
                    tree_probs,
                    matrix,
                    row_start,
                    tile_out,
                    num_outputs,
                );
            }
        }
    }

    if !raw_margin {
        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
            apply_post_transform_row(post_transform, row_slice);
        }
    }
}

/// Evaluates a native vector-leaf (`leaf_vector_dim == num_outputs >= 2`) pure-numerical
/// [`FlatTree`] slice across a tile using 2D L1d-batched AVX2 `FlatArrayTreeF32`, Hybrid Top-6,
/// and general `FlatArrayTree` kernels with zero regression on scalar `leaf_vector_dim == 1` paths.
#[allow(unsafe_code, clippy::too_many_arguments)]
fn eval_tile_vector_flat_numerical<M: MatrixRows>(
    trees: &[FlatTree],
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    matrix: &M,
    row_start: usize,
    tile_out: &mut [f64],
    scratch: &mut ArrayTreeScratch,
    simd_mode: PredictSimdMode,
) {
    let num_outputs = base_scores.len();
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if trees.len() >= 2
        && let Some((data, n_cols)) = matrix.row_major_f32()
        && tile_rows >= ARRAY_TREE_MAX_MIN_TILE_ROWS
        && simd_mode.has_avx512()
        && n_cols <= predict_avx512::AVX512_MAX_GATHER_COLS
    {
        predict_avx512::eval_tile_vector_flat_avx512(
            trees,
            base_scores,
            post_transform,
            raw_margin,
            data,
            n_cols,
            row_start,
            tile_out,
            scratch,
        );
        return;
    }

    for row_slice in tile_out.chunks_exact_mut(num_outputs) {
        row_slice.copy_from_slice(base_scores);
    }

    #[cfg(target_arch = "x86_64")]
    if trees.len() >= 2
        && let Some((data, n_cols)) = matrix.row_major_f32()
        && n_cols <= (i32::MAX as usize) / 8
        && tile_rows > avx2_f32_l1d_sub_tile(n_cols, num_outputs)
        && tile_rows >= ARRAY_TREE_MAX_MIN_TILE_ROWS
        && simd_mode.has_avx2()
    {
        let sub_tile = avx2_f32_l1d_sub_tile(n_cols, num_outputs);
        assert!(
            row_start
                .checked_add(tile_rows)
                .is_some_and(|end| end <= matrix.n_rows()),
            "validated numerical vector-flat tile row bounds violated"
        );
        let mut batch_trees = [const { FlatArrayTreeF32::empty() }; AVX2_F32_TREE_BATCH];
        let mut batch_cont = [[0u32; ARRAY_TREE_MAX_LEAVES]; AVX2_F32_TREE_BATCH];
        let mut batch_lids = [[0u32; ARRAY_TREE_MAX_LEAVES]; AVX2_F32_TREE_BATCH];
        let mut batch_meta = [Avx2BatchTreeMeta::EMPTY; AVX2_F32_TREE_BATCH];
        let mut t_idx = 0usize;
        while t_idx < trees.len() {
            let lead_tree = &trees[t_idx];
            if lead_tree.max_depth() >= 1 {
                let mut batch_len = 0usize;
                let mut batch_bytes = 0usize;
                while batch_len < AVX2_F32_TREE_BATCH && t_idx + batch_len < trees.len() {
                    let t = t_idx + batch_len;
                    let tree = &trees[t];
                    let d = tree.max_depth();
                    if d == 0 {
                        break;
                    }
                    let prob_bytes = (tree.num_leaves() as usize)
                        .saturating_mul(num_outputs)
                        .saturating_mul(core::mem::size_of::<f64>());
                    let next_bytes = tree_batch_active_bytes(
                        tree,
                        core::mem::size_of::<FlatArrayTreeF32>(),
                        prob_bytes,
                    );
                    if batch_len > 0
                        && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                    {
                        break;
                    }
                    assert!(
                        tree.n_features() <= n_cols,
                        "validated numerical vector-flat tile feature bounds violated"
                    );
                    if d <= ARRAY_TREE_MAX_DEPTH as u32 {
                        let any_dr = batch_trees[batch_len].load_from_flat_tree(
                            tree.nodes(),
                            d as usize,
                            &mut scratch.src_nodes,
                        );
                        populate_slot_leaf_ids_complete(
                            tree.nodes(),
                            d as usize,
                            &scratch.src_nodes,
                            &mut batch_lids[batch_len],
                        );
                        batch_meta[batch_len] = Avx2BatchTreeMeta {
                            tree_idx: t,
                            depth_tag: d as u8,
                            any_default_right: any_dr,
                            tail_cmp_mode: 0,
                            cont_mask: 0,
                        };
                    } else {
                        let (cont_mask, any_dr) = batch_trees[batch_len]
                            .load_from_flat_tree_hybrid(tree.nodes(), &mut scratch.src_nodes);
                        batch_cont[batch_len].copy_from_slice(
                            &scratch.src_nodes
                                [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES],
                        );
                        populate_slot_leaf_ids_hybrid(
                            tree.nodes(),
                            cont_mask,
                            &batch_cont[batch_len],
                            &mut batch_lids[batch_len],
                        );
                        batch_meta[batch_len] = Avx2BatchTreeMeta {
                            tree_idx: t,
                            depth_tag: (ARRAY_TREE_MAX_DEPTH + 1) as u8,
                            any_default_right: any_dr,
                            tail_cmp_mode: tree_num_cmp_mode(tree),
                            cont_mask,
                        };
                    }
                    batch_bytes = batch_bytes.saturating_add(next_bytes);
                    batch_len += 1;
                }
                if batch_len == 1 {
                    let meta = batch_meta[0];
                    let tree = &trees[meta.tree_idx];
                    let tree_probs = tree
                        .leaf_values()
                        .expect("vector-leaf FlatTree must carry leaf_values slab");
                    if (meta.depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
                        avx2_array_f32::eval_loaded_shared(
                            &batch_trees[0],
                            &batch_lids[0],
                            meta.depth_tag as usize,
                            meta.any_default_right,
                            tree_probs,
                            data,
                            n_cols,
                            row_start,
                            tile_out,
                            num_outputs,
                        );
                    } else {
                        avx2_array_f32::eval_loaded_hybrid_shared(
                            &batch_trees[0],
                            &batch_cont[0],
                            &batch_lids[0],
                            meta.cont_mask,
                            meta.any_default_right,
                            meta.tail_cmp_mode,
                            tree.nodes(),
                            tree_probs,
                            data,
                            n_cols,
                            row_start,
                            tile_out,
                            num_outputs,
                            &mut scratch.tile_lids,
                            &mut scratch.tail_rows,
                            &mut scratch.tail_nodes,
                        );
                    }
                } else {
                    let mut sub_off = 0usize;
                    while sub_off < tile_rows {
                        let sub_len = (tile_rows - sub_off).min(sub_tile);
                        let sub_out =
                            &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                        for b in 0..batch_len {
                            let meta = batch_meta[b];
                            let tree = &trees[meta.tree_idx];
                            let tree_probs = tree
                                .leaf_values()
                                .expect("vector-leaf FlatTree must carry leaf_values slab");
                            if (meta.depth_tag as usize) <= ARRAY_TREE_MAX_DEPTH {
                                avx2_array_f32::eval_loaded_shared(
                                    &batch_trees[b],
                                    &batch_lids[b],
                                    meta.depth_tag as usize,
                                    meta.any_default_right,
                                    tree_probs,
                                    data,
                                    n_cols,
                                    row_start + sub_off,
                                    sub_out,
                                    num_outputs,
                                );
                            } else {
                                avx2_array_f32::eval_loaded_hybrid_shared(
                                    &batch_trees[b],
                                    &batch_cont[b],
                                    &batch_lids[b],
                                    meta.cont_mask,
                                    meta.any_default_right,
                                    meta.tail_cmp_mode,
                                    tree.nodes(),
                                    tree_probs,
                                    data,
                                    n_cols,
                                    row_start + sub_off,
                                    sub_out,
                                    num_outputs,
                                    &mut scratch.tile_lids,
                                    &mut scratch.tail_rows,
                                    &mut scratch.tail_nodes,
                                );
                            }
                        }
                        sub_off += sub_len;
                    }
                }
                t_idx += batch_len;
            } else {
                let lid = lead_tree.nodes()[0].right_child_or_leaf_id;
                let tree_probs = lead_tree
                    .leaf_values()
                    .expect("vector-leaf FlatTree must carry leaf_values slab");
                for row_out in tile_out.chunks_exact_mut(num_outputs) {
                    acc_shared_probs_1(row_out, lid, tree_probs, num_outputs);
                }
                t_idx += 1;
            }
        }
        if !raw_margin {
            for row_slice in tile_out.chunks_exact_mut(num_outputs) {
                apply_post_transform_row(post_transform, row_slice);
            }
        }
        return;
    }

    let gen_sub_tile = general_l1d_sub_tile(matrix.feature_cols(), num_outputs);
    if trees.len() >= 2 && tile_rows > gen_sub_tile && tile_rows >= ARRAY_TREE_MAX_MIN_TILE_ROWS {
        assert!(
            row_start
                .checked_add(tile_rows)
                .is_some_and(|end| end <= matrix.n_rows()),
            "validated numerical vector-flat tile row bounds violated"
        );
        let mut batch_trees = [const { FlatArrayTree::empty() }; GENERAL_TREE_BATCH];
        let mut batch_cont = [[0u32; ARRAY_TREE_MAX_LEAVES]; GENERAL_TREE_BATCH];
        let mut batch_lids = [[0u32; ARRAY_TREE_MAX_LEAVES]; GENERAL_TREE_BATCH];
        let mut batch_meta = [GeneralBatchTreeMeta::EMPTY; GENERAL_TREE_BATCH];
        let mut t_idx = 0usize;
        while t_idx < trees.len() {
            let lead_tree = &trees[t_idx];
            if lead_tree.max_depth() >= 1 {
                let mut batch_len = 0usize;
                let mut batch_bytes = 0usize;
                while batch_len < GENERAL_TREE_BATCH && t_idx + batch_len < trees.len() {
                    let t = t_idx + batch_len;
                    let tree = &trees[t];
                    let d = tree.max_depth();
                    if d == 0 {
                        break;
                    }
                    let prob_bytes = (tree.num_leaves() as usize)
                        .saturating_mul(num_outputs)
                        .saturating_mul(core::mem::size_of::<f64>());
                    let next_bytes = tree_batch_active_bytes(
                        tree,
                        core::mem::size_of::<FlatArrayTree>(),
                        prob_bytes,
                    );
                    if batch_len > 0
                        && batch_bytes.saturating_add(next_bytes) > L1D_TREE_BATCH_BUDGET_BYTES
                    {
                        break;
                    }
                    assert!(
                        tree.n_features() <= matrix.feature_cols(),
                        "validated numerical vector-flat tile feature bounds violated"
                    );
                    let cmp_mode = tree_num_cmp_mode(tree);
                    let (depth_tag, cont_mask, any_dr) = if d <= ARRAY_TREE_MAX_DEPTH as u32 {
                        let any_dr = batch_trees[batch_len].load_from_flat_tree(
                            tree.nodes(),
                            d as usize,
                            &mut scratch.src_nodes,
                        );
                        populate_slot_leaf_ids_complete(
                            tree.nodes(),
                            d as usize,
                            &scratch.src_nodes,
                            &mut batch_lids[batch_len],
                        );
                        (d as u8, 0, any_dr)
                    } else {
                        let (cm, any_dr) = batch_trees[batch_len]
                            .load_from_flat_tree_hybrid(tree.nodes(), &mut scratch.src_nodes);
                        batch_cont[batch_len].copy_from_slice(
                            &scratch.src_nodes
                                [ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES],
                        );
                        populate_slot_leaf_ids_hybrid(
                            tree.nodes(),
                            cm,
                            &batch_cont[batch_len],
                            &mut batch_lids[batch_len],
                        );
                        ((ARRAY_TREE_MAX_DEPTH + 1) as u8, cm, any_dr)
                    };
                    batch_meta[batch_len] = GeneralBatchTreeMeta {
                        tree_idx: t,
                        depth_tag,
                        mode: select_array_mode(cmp_mode, any_dr),
                        cont_mask,
                    };
                    batch_bytes = batch_bytes.saturating_add(next_bytes);
                    batch_len += 1;
                }
                let mut bufs = HybridSparseLidBuffers {
                    tile_lids: &mut scratch.tile_lids,
                    tail_rows: &mut scratch.tail_rows,
                    tail_nodes: &mut scratch.tail_nodes,
                };
                if batch_len == 1 {
                    let meta = batch_meta[0];
                    let tree = &trees[meta.tree_idx];
                    let tree_probs = tree
                        .leaf_values()
                        .expect("vector-leaf FlatTree must carry leaf_values slab");
                    // SAFETY: Upfront `assert!`s prove row/feature bounds and materialized tables match `tree`.
                    unsafe {
                        eval_loaded_general_tree_shared(
                            &batch_trees[0],
                            &batch_cont[0],
                            &batch_lids[0],
                            meta.depth_tag,
                            meta.mode,
                            meta.cont_mask,
                            tree.nodes(),
                            tree_probs,
                            matrix,
                            row_start,
                            tile_out,
                            num_outputs,
                            &mut bufs,
                        );
                    }
                } else {
                    let mut sub_off = 0usize;
                    while sub_off < tile_rows {
                        let sub_len = (tile_rows - sub_off).min(gen_sub_tile);
                        let sub_out =
                            &mut tile_out[sub_off * num_outputs..(sub_off + sub_len) * num_outputs];
                        for b in 0..batch_len {
                            let meta = batch_meta[b];
                            let tree = &trees[meta.tree_idx];
                            let tree_probs = tree
                                .leaf_values()
                                .expect("vector-leaf FlatTree must carry leaf_values slab");
                            // SAFETY: Upfront `assert!`s prove row/feature bounds and materialized tables match `tree`.
                            unsafe {
                                eval_loaded_general_tree_shared(
                                    &batch_trees[b],
                                    &batch_cont[b],
                                    &batch_lids[b],
                                    meta.depth_tag,
                                    meta.mode,
                                    meta.cont_mask,
                                    tree.nodes(),
                                    tree_probs,
                                    matrix,
                                    row_start + sub_off,
                                    sub_out,
                                    num_outputs,
                                    &mut bufs,
                                );
                            }
                        }
                        sub_off += sub_len;
                    }
                }
                t_idx += batch_len;
            } else {
                let lid = lead_tree.nodes()[0].right_child_or_leaf_id;
                let tree_probs = lead_tree
                    .leaf_values()
                    .expect("vector-leaf FlatTree must carry leaf_values slab");
                for row_out in tile_out.chunks_exact_mut(num_outputs) {
                    acc_shared_probs_1(row_out, lid, tree_probs, num_outputs);
                }
                t_idx += 1;
            }
        }
        if !raw_margin {
            for row_slice in tile_out.chunks_exact_mut(num_outputs) {
                apply_post_transform_row(post_transform, row_slice);
            }
        }
        return;
    }

    for tree in trees {
        let tree_probs = tree
            .leaf_values()
            .expect("vector-leaf FlatTree must carry leaf_values slab");
        eval_numerical_tree_tile_shared(
            tree,
            tree_probs,
            matrix,
            row_start,
            tile_out,
            num_outputs,
            scratch,
            simd_mode,
        );
    }

    if !raw_margin {
        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
            apply_post_transform_row(post_transform, row_slice);
        }
    }
}

/// Evaluates a native vector-leaf (`leaf_vector_dim == num_outputs >= 2`) [`FlatTree`] slice
/// containing at least one categorical or `ZERO_AS_MISSING` split with deterministic earliest-row
/// error reporting.
#[allow(clippy::too_many_arguments)]
fn eval_tile_vector_flat_categorical<M: MatrixRows>(
    trees: &[FlatTree],
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    matrix: &M,
    tile_row_start: usize,
    global_row_start: usize,
    tile_out: &mut [f64],
    earliest_err_row: &AtomicUsize,
    scratch: &mut ArrayTreeScratch,
    simd_mode: PredictSimdMode,
) {
    let num_outputs = base_scores.len();
    let tile_rows = tile_out.len() / num_outputs;
    if tile_rows == 0 || global_row_start >= earliest_err_row.load(Ordering::Relaxed) {
        return;
    }
    for row_slice in tile_out.chunks_exact_mut(num_outputs) {
        row_slice.copy_from_slice(base_scores);
    }

    let mut active_rows = tile_rows;
    for tree in trees {
        let global_err = earliest_err_row.load(Ordering::Relaxed);
        if global_err != usize::MAX {
            if global_row_start >= global_err {
                return;
            }
            let cap = global_err - global_row_start;
            if cap < active_rows {
                active_rows = cap;
            }
            if active_rows == 0 {
                return;
            }
        }

        let tree_probs = tree
            .leaf_values()
            .expect("vector-leaf FlatTree must carry leaf_values slab");
        if tree.is_fast_numerical() {
            if global_err != usize::MAX {
                continue;
            }
            eval_numerical_tree_tile_shared(
                tree,
                tree_probs,
                matrix,
                tile_row_start,
                &mut tile_out[..active_rows * num_outputs],
                num_outputs,
                scratch,
                simd_mode,
            );
        } else {
            for lr in 0..active_rows {
                let gr = global_row_start + lr;
                if gr >= earliest_err_row.load(Ordering::Relaxed) {
                    active_rows = lr;
                    break;
                }
                match eval_tree_general_leaf(tree, matrix.row(tile_row_start + lr)) {
                    Ok(leaf) => {
                        acc_shared_probs_1(
                            &mut tile_out[lr * num_outputs..(lr + 1) * num_outputs],
                            leaf.right_child_or_leaf_id,
                            tree_probs,
                            num_outputs,
                        );
                    }
                    Err(_) => {
                        earliest_err_row.fetch_min(gr, Ordering::Relaxed);
                        active_rows = lr;
                        break;
                    }
                }
            }
            if active_rows == 0 {
                return;
            }
        }
    }

    if active_rows == tile_rows
        && !raw_margin
        && earliest_err_row.load(Ordering::Relaxed) == usize::MAX
    {
        for row_slice in tile_out.chunks_exact_mut(num_outputs) {
            apply_post_transform_row(post_transform, row_slice);
        }
    }
}

/// Fills `out` (`n_rows * base_scores.len()`) with post-transformed (or raw) `base_scores` for
/// empty ensembles or empty `tree_range` queries with zero heap allocation.
fn fill_base_scores_into(
    base_scores: &[f64],
    post_transform: PostTransform,
    raw_margin: bool,
    n_rows: usize,
    out: &mut [f64],
) {
    let num_outputs = base_scores.len();
    debug_assert_eq!(out.len(), n_rows * num_outputs);
    if n_rows == 0 {
        return;
    }
    if num_outputs == 1 {
        let mut val = [base_scores[0]];
        if !raw_margin {
            apply_post_transform_scalar(post_transform, &mut val);
        }
        out.fill(val[0]);
        return;
    }
    let (first_row, rest) = out.split_at_mut(num_outputs);
    first_row.copy_from_slice(base_scores);
    if !raw_margin {
        apply_post_transform_row(post_transform, first_row);
    }
    for row_slice in rest.chunks_exact_mut(num_outputs) {
        row_slice.copy_from_slice(first_row);
    }
}

/// Per-worker hoisted scratch for Hybrid Top-6 (`d > 6`) [`FlatTree`] `predict_leaf_matrix`
/// evaluation (`~2.6 KiB`, initialized once per active worker thread instead of per chunk).
#[cfg(target_arch = "x86_64")]
struct LeafMatrixHybridScratch {
    arr: FlatArrayTreeF32,
    slot_lids: [u32; ARRAY_TREE_MAX_LEAVES],
    src_nodes: [u32; ARRAY_TREE_MAX_HEAP_NODES],
    cont_nodes: [u32; ARRAY_TREE_MAX_LEAVES],
    tile_lids: [u32; HYBRID_SUB_TILE],
    tail_rows: [u16; HYBRID_SUB_TILE],
    tail_nodes: [u32; HYBRID_SUB_TILE],
}

#[cfg(target_arch = "x86_64")]
impl LeafMatrixHybridScratch {
    #[inline]
    const fn new() -> Self {
        Self {
            arr: FlatArrayTreeF32::empty(),
            slot_lids: [0; ARRAY_TREE_MAX_LEAVES],
            src_nodes: [0; ARRAY_TREE_MAX_HEAP_NODES],
            cont_nodes: [0; ARRAY_TREE_MAX_LEAVES],
            tile_lids: [0; HYBRID_SUB_TILE],
            tail_rows: [0; HYBRID_SUB_TILE],
            tail_nodes: [0; HYBRID_SUB_TILE],
        }
    }
}

/// Per-worker hoisted scratch for `1 <= d <= 6` batched (plus optional `d > 6` Hybrid Top-6)
/// [`FlatTree`] `predict_leaf_matrix` evaluation (initialized once per active worker thread).
#[cfg(target_arch = "x86_64")]
struct LeafMatrixBatchScratch {
    arrs_16: [FlatArrayTreeF32; 16],
    slot_lids_16: [[u32; ARRAY_TREE_MAX_LEAVES]; 16],
    depths_16: [usize; 16],
    hybrid: LeafMatrixHybridScratch,
}

#[cfg(target_arch = "x86_64")]
impl LeafMatrixBatchScratch {
    #[inline]
    const fn new() -> Self {
        Self {
            arrs_16: [const { FlatArrayTreeF32::empty() }; 16],
            slot_lids_16: [[0; ARRAY_TREE_MAX_LEAVES]; 16],
            depths_16: [0; 16],
            hybrid: LeafMatrixHybridScratch::new(),
        }
    }
}

/// Populates a row-major `chunk_rows * num_trees` leaf-ID chunk for a [`FlatTree`] ensemble.
#[allow(clippy::too_many_arguments, unsafe_code)]
fn eval_leaf_matrix_flat_chunk<M: MatrixRows>(
    trees: &[FlatTree],
    all_fast_numerical: bool,
    matrix: &M,
    chunk_start: usize,
    chunk: &mut [u32],
    earliest_err_row: &AtomicUsize,
    simd_mode: PredictSimdMode,
    #[cfg(target_arch = "x86_64")] mut batch_scratch: Option<&mut LeafMatrixBatchScratch>,
    #[cfg(target_arch = "x86_64")] mut hybrid_scratch: Option<&mut LeafMatrixHybridScratch>,
) {
    let num_trees = trees.len();
    let chunk_rows = chunk.len() / num_trees;
    if chunk_rows == 0 {
        return;
    }
    if all_fast_numerical {
        assert!(
            chunk_start
                .checked_add(chunk_rows)
                .is_some_and(|end| end <= matrix.n_rows()),
            "validated flat leaf-matrix row bounds violated"
        );
        for tree in trees {
            if tree.max_depth() > 0 {
                assert!(
                    tree.n_features() <= matrix.feature_cols(),
                    "validated flat leaf-matrix feature bounds violated"
                );
            }
        }

        #[cfg(target_arch = "x86_64")]
        if chunk_rows >= 16
            && let Some((data, n_cols)) = matrix.row_major_f32()
            && n_cols <= predict_avx512::AVX512_MAX_GATHER_COLS
            && simd_mode.has_avx512()
            && (batch_scratch.is_some() || hybrid_scratch.is_some())
        {
            let mut chunk_has_nan: Option<bool> = None;
            let mut t_off = 0usize;
            while t_off < num_trees {
                let tree = &trees[t_off];
                let d = tree.max_depth();
                if d == 0 {
                    let lid = tree.nodes()[0].leaf_id();
                    for r in 0..chunk_rows {
                        chunk[r * num_trees + t_off] = lid;
                    }
                    t_off += 1;
                } else if d <= ARRAY_TREE_MAX_DEPTH as u32
                    && let Some(bs) = batch_scratch.as_deref_mut()
                {
                    let has_nan = *chunk_has_nan.get_or_insert_with(|| {
                        predict_avx512::slice_has_nan_f32(
                            &data[chunk_start * n_cols..(chunk_start + chunk_rows) * n_cols],
                        )
                    });
                    let mut batch_len = 0usize;
                    let mut batch_any_dr = false;
                    while batch_len < 16 && t_off + batch_len < num_trees {
                        let t = &trees[t_off + batch_len];
                        let td = t.max_depth();
                        if td == 0 || td > ARRAY_TREE_MAX_DEPTH as u32 {
                            break;
                        }
                        let du = td as usize;
                        let any_dr = bs.arrs_16[batch_len].load_from_flat_tree(
                            t.nodes(),
                            du,
                            &mut bs.hybrid.src_nodes,
                        );
                        populate_slot_leaf_ids_complete(
                            t.nodes(),
                            du,
                            &bs.hybrid.src_nodes,
                            &mut bs.slot_lids_16[batch_len],
                        );
                        bs.depths_16[batch_len] = du;
                        batch_any_dr |= any_dr;
                        batch_len += 1;
                    }
                    predict_avx512::eval_rm_leaf_batch_flat(
                        &bs.arrs_16,
                        &bs.slot_lids_16,
                        &bs.depths_16,
                        batch_len,
                        batch_any_dr && has_nan,
                        data,
                        n_cols,
                        chunk_start,
                        chunk,
                        num_trees,
                        t_off,
                    );
                    t_off += batch_len;
                } else if d > ARRAY_TREE_MAX_DEPTH as u32
                    && chunk_rows >= flat_tree_min_simd_tile_rows(d, tree.num_leaves(), 16)
                {
                    let hs: &mut LeafMatrixHybridScratch = match batch_scratch.as_deref_mut() {
                        Some(bs) => &mut bs.hybrid,
                        None => hybrid_scratch
                            .as_deref_mut()
                            .expect("hybrid leaf-matrix scratch must be present"),
                    };
                    let has_nan = *chunk_has_nan.get_or_insert_with(|| {
                        predict_avx512::slice_has_nan_f32(
                            &data[chunk_start * n_cols..(chunk_start + chunk_rows) * n_cols],
                        )
                    });
                    let cmp_mode = tree_num_cmp_mode(tree);
                    let (cont_mask, any_dr) = if !has_nan {
                        match cmp_mode {
                            // SAFETY: `tree` is validated fast-numerical with `d > 6`.
                            NUM_CMP_LE => unsafe {
                                hs.arr.load_from_flat_tree_hybrid_fast::<NUM_CMP_LE, true>(
                                    tree.nodes(),
                                    &mut hs.src_nodes,
                                    &mut hs.cont_nodes,
                                )
                            },
                            // SAFETY: Same contract.
                            NUM_CMP_LT => unsafe {
                                hs.arr.load_from_flat_tree_hybrid_fast::<NUM_CMP_LT, true>(
                                    tree.nodes(),
                                    &mut hs.src_nodes,
                                    &mut hs.cont_nodes,
                                )
                            },
                            // SAFETY: Same contract.
                            _ => unsafe {
                                hs.arr
                                    .load_from_flat_tree_hybrid_fast::<NUM_CMP_MIXED, true>(
                                        tree.nodes(),
                                        &mut hs.src_nodes,
                                        &mut hs.cont_nodes,
                                    )
                            },
                        }
                    } else {
                        let (cm, adr) = hs
                            .arr
                            .load_from_flat_tree_hybrid(tree.nodes(), &mut hs.src_nodes);
                        hs.cont_nodes.copy_from_slice(
                            &hs.src_nodes[ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES],
                        );
                        (cm, adr)
                    };
                    populate_slot_leaf_ids_hybrid(
                        tree.nodes(),
                        cont_mask,
                        &hs.cont_nodes,
                        &mut hs.slot_lids,
                    );
                    predict_avx512::eval_loaded_hybrid_leaf_ids(
                        &hs.arr,
                        &hs.cont_nodes,
                        &hs.slot_lids,
                        cont_mask,
                        any_dr && has_nan,
                        !has_nan,
                        cmp_mode,
                        tree.n_features(),
                        tree.nodes(),
                        data,
                        n_cols,
                        chunk_start,
                        chunk,
                        num_trees,
                        t_off,
                        &mut hs.tile_lids,
                        &mut hs.tail_rows,
                        &mut hs.tail_nodes,
                    );
                    t_off += 1;
                } else {
                    let mut p_len = 0usize;
                    while p_len < 8 && t_off + p_len < num_trees {
                        let t = &trees[t_off + p_len];
                        let td = t.max_depth();
                        if td == 0
                            || (td <= ARRAY_TREE_MAX_DEPTH as u32 && batch_scratch.is_some())
                            || (td > ARRAY_TREE_MAX_DEPTH as u32
                                && chunk_rows
                                    >= flat_tree_min_simd_tile_rows(td, t.num_leaves(), 16))
                        {
                            break;
                        }
                        p_len += 1;
                    }
                    eval_leaf_matrix_flat_portable_batch(
                        &trees[t_off..t_off + p_len],
                        matrix,
                        chunk_start,
                        chunk,
                        num_trees,
                        t_off,
                    );
                    t_off += p_len;
                }
            }
            return;
        }

        #[cfg(target_arch = "x86_64")]
        if chunk_rows >= 32
            && let Some((data, n_cols)) = matrix.row_major_f32()
            && n_cols <= (i32::MAX as usize) / 8
            && simd_mode.has_avx2()
            && (batch_scratch.is_some() || hybrid_scratch.is_some())
        {
            let mut chunk_has_nan: Option<bool> = None;
            let mut t_off = 0usize;
            while t_off < num_trees {
                let tree = &trees[t_off];
                let d = tree.max_depth();
                if d == 0 {
                    let lid = tree.nodes()[0].leaf_id();
                    for r in 0..chunk_rows {
                        chunk[r * num_trees + t_off] = lid;
                    }
                    t_off += 1;
                } else if d <= ARRAY_TREE_MAX_DEPTH as u32
                    && let Some(bs) = batch_scratch.as_deref_mut()
                {
                    let has_nan = *chunk_has_nan.get_or_insert_with(|| {
                        avx2_array_f32::slice_has_nan_f32(
                            &data[chunk_start * n_cols..(chunk_start + chunk_rows) * n_cols],
                        )
                    });
                    let mut batch_len = 0usize;
                    let mut batch_any_dr = false;
                    while batch_len < 8 && t_off + batch_len < num_trees {
                        let t = &trees[t_off + batch_len];
                        let td = t.max_depth();
                        if td == 0 || td > ARRAY_TREE_MAX_DEPTH as u32 {
                            break;
                        }
                        let du = td as usize;
                        let any_dr = bs.arrs_16[batch_len].load_from_flat_tree(
                            t.nodes(),
                            du,
                            &mut bs.hybrid.src_nodes,
                        );
                        populate_slot_leaf_ids_complete(
                            t.nodes(),
                            du,
                            &bs.hybrid.src_nodes,
                            &mut bs.slot_lids_16[batch_len],
                        );
                        bs.depths_16[batch_len] = du;
                        batch_any_dr |= any_dr;
                        batch_len += 1;
                    }
                    let arrs8: &[FlatArrayTreeF32; 8] = (&bs.arrs_16[..8]).try_into().unwrap();
                    let lids8: &[[u32; ARRAY_TREE_MAX_LEAVES]; 8] =
                        (&bs.slot_lids_16[..8]).try_into().unwrap();
                    let depths8: &[usize; 8] = (&bs.depths_16[..8]).try_into().unwrap();
                    avx2_array_f32::eval_rm_leaf_batch_flat(
                        arrs8,
                        lids8,
                        depths8,
                        batch_len,
                        batch_any_dr && has_nan,
                        data,
                        n_cols,
                        chunk_start,
                        chunk,
                        num_trees,
                        t_off,
                    );
                    t_off += batch_len;
                } else if d > ARRAY_TREE_MAX_DEPTH as u32
                    && chunk_rows >= flat_tree_min_simd_tile_rows(d, tree.num_leaves(), 8)
                {
                    let hs: &mut LeafMatrixHybridScratch = match batch_scratch.as_deref_mut() {
                        Some(bs) => &mut bs.hybrid,
                        None => hybrid_scratch
                            .as_deref_mut()
                            .expect("hybrid leaf-matrix scratch must be present"),
                    };
                    let has_nan = *chunk_has_nan.get_or_insert_with(|| {
                        avx2_array_f32::slice_has_nan_f32(
                            &data[chunk_start * n_cols..(chunk_start + chunk_rows) * n_cols],
                        )
                    });
                    let cmp_mode = tree_num_cmp_mode(tree);
                    let (cont_mask, any_dr) = if !has_nan {
                        match cmp_mode {
                            // SAFETY: `tree` is validated fast-numerical with `d > 6`.
                            NUM_CMP_LE => unsafe {
                                hs.arr.load_from_flat_tree_hybrid_fast::<NUM_CMP_LE, true>(
                                    tree.nodes(),
                                    &mut hs.src_nodes,
                                    &mut hs.cont_nodes,
                                )
                            },
                            // SAFETY: Same contract.
                            NUM_CMP_LT => unsafe {
                                hs.arr.load_from_flat_tree_hybrid_fast::<NUM_CMP_LT, true>(
                                    tree.nodes(),
                                    &mut hs.src_nodes,
                                    &mut hs.cont_nodes,
                                )
                            },
                            // SAFETY: Same contract.
                            _ => unsafe {
                                hs.arr
                                    .load_from_flat_tree_hybrid_fast::<NUM_CMP_MIXED, true>(
                                        tree.nodes(),
                                        &mut hs.src_nodes,
                                        &mut hs.cont_nodes,
                                    )
                            },
                        }
                    } else {
                        let (cm, adr) = hs
                            .arr
                            .load_from_flat_tree_hybrid(tree.nodes(), &mut hs.src_nodes);
                        hs.cont_nodes.copy_from_slice(
                            &hs.src_nodes[ARRAY_TREE_INTERNAL_SLOTS..ARRAY_TREE_MAX_HEAP_NODES],
                        );
                        (cm, adr)
                    };
                    populate_slot_leaf_ids_hybrid(
                        tree.nodes(),
                        cont_mask,
                        &hs.cont_nodes,
                        &mut hs.slot_lids,
                    );
                    avx2_array_f32::eval_loaded_hybrid_leaf_ids(
                        &hs.arr,
                        &hs.cont_nodes,
                        &hs.slot_lids,
                        cont_mask,
                        any_dr && has_nan,
                        !has_nan,
                        cmp_mode,
                        tree.n_features(),
                        tree.nodes(),
                        data,
                        n_cols,
                        chunk_start,
                        chunk,
                        num_trees,
                        t_off,
                        &mut hs.tile_lids,
                        &mut hs.tail_rows,
                        &mut hs.tail_nodes,
                    );
                    t_off += 1;
                } else {
                    let mut p_len = 0usize;
                    while p_len < 8 && t_off + p_len < num_trees {
                        let t = &trees[t_off + p_len];
                        let td = t.max_depth();
                        if td == 0
                            || (td <= ARRAY_TREE_MAX_DEPTH as u32 && batch_scratch.is_some())
                            || (td > ARRAY_TREE_MAX_DEPTH as u32
                                && chunk_rows
                                    >= flat_tree_min_simd_tile_rows(td, t.num_leaves(), 8))
                        {
                            break;
                        }
                        p_len += 1;
                    }
                    eval_leaf_matrix_flat_portable_batch(
                        &trees[t_off..t_off + p_len],
                        matrix,
                        chunk_start,
                        chunk,
                        num_trees,
                        t_off,
                    );
                    t_off += p_len;
                }
            }
            return;
        }

        #[cfg(target_arch = "x86_64")]
        let _ = (&mut batch_scratch, &mut hybrid_scratch);

        let mut t_off = 0usize;
        while t_off < num_trees {
            let batch_len = (num_trees - t_off).min(8);
            eval_leaf_matrix_flat_portable_batch(
                &trees[t_off..t_off + batch_len],
                matrix,
                chunk_start,
                chunk,
                num_trees,
                t_off,
            );
            t_off += batch_len;
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    let _ = (&mut batch_scratch, &mut hybrid_scratch);

    for lr in 0..chunk_rows {
        let gr = chunk_start + lr;
        if gr >= earliest_err_row.load(Ordering::Relaxed) {
            break;
        }
        let row = matrix.row(gr);
        let row_out = &mut chunk[lr * num_trees..(lr + 1) * num_trees];
        for (t_col, tree) in trees.iter().enumerate() {
            match eval_tree_general_leaf(tree, row) {
                Ok(leaf) => row_out[t_col] = leaf.leaf_id(),
                Err(_) => {
                    earliest_err_row.fetch_min(gr, Ordering::Relaxed);
                    return;
                }
            }
        }
    }
}

/// Evaluates up to `8` pure-numerical [`FlatTree`]s across `chunk` via 8-row lockstep traversal
/// and contiguous per-row slices into `chunk`.
#[allow(unsafe_code)]
fn eval_leaf_matrix_flat_portable_batch<M: MatrixRows>(
    batch: &[FlatTree],
    matrix: &M,
    chunk_start: usize,
    chunk: &mut [u32],
    num_trees: usize,
    tree_col_start: usize,
) {
    let batch_len = batch.len();
    let chunk_rows = chunk.len() / num_trees;
    let mut buf = [[0u32; 8]; 8];
    let mut lr = 0usize;
    while lr + 8 <= chunk_rows {
        // SAFETY: Caller asserted `chunk_start + chunk_rows <= matrix.n_rows()`.
        let rows = unsafe { matrix.fast_rows8(chunk_start + lr) };
        for (b, tree) in batch.iter().enumerate() {
            let nodes = tree.nodes();
            if tree.max_depth() == 0 {
                let lid = nodes[0].leaf_id();
                for row_buf in &mut buf {
                    row_buf[b] = lid;
                }
            } else {
                let leaves = match tree_num_cmp_mode(tree) {
                    // SAFETY: Caller asserted validated fast-numerical tree and feature bounds.
                    NUM_CMP_LE => unsafe {
                        eval_tree_numerical_leaf_nodes_8::<NUM_CMP_LE, _>(nodes, rows)
                    },
                    // SAFETY: Same contract.
                    NUM_CMP_LT => unsafe {
                        eval_tree_numerical_leaf_nodes_8::<NUM_CMP_LT, _>(nodes, rows)
                    },
                    // SAFETY: Same contract.
                    _ => unsafe {
                        eval_tree_numerical_leaf_nodes_8::<NUM_CMP_MIXED, _>(nodes, rows)
                    },
                };
                for (row_buf, leaf) in buf.iter_mut().zip(leaves) {
                    row_buf[b] = leaf.leaf_id();
                }
            }
        }
        for (lane, row_buf) in buf.iter().enumerate() {
            let off = (lr + lane) * num_trees + tree_col_start;
            chunk[off..off + batch_len].copy_from_slice(&row_buf[..batch_len]);
        }
        lr += 8;
    }
    while lr < chunk_rows {
        let row = matrix.row(chunk_start + lr);
        let off = lr * num_trees + tree_col_start;
        for (b, tree) in batch.iter().enumerate() {
            let nodes = tree.nodes();
            chunk[off + b] = if tree.max_depth() == 0 {
                nodes[0].leaf_id()
            } else {
                match tree_num_cmp_mode(tree) {
                    NUM_CMP_LE => {
                        finish_numerical_leaf_from_idx::<NUM_CMP_LE, _>(nodes, 0, row).leaf_id()
                    }
                    NUM_CMP_LT => {
                        finish_numerical_leaf_from_idx::<NUM_CMP_LT, _>(nodes, 0, row).leaf_id()
                    }
                    _ => {
                        finish_numerical_leaf_from_idx::<NUM_CMP_MIXED, _>(nodes, 0, row).leaf_id()
                    }
                }
            };
        }
        lr += 1;
    }
}

/// Populates a row-major `chunk_rows * num_trees` leaf-ID chunk for an [`ObliviousTree`] ensemble.
#[allow(clippy::too_many_arguments, unsafe_code)]
fn eval_leaf_matrix_oblivious_chunk<M: MatrixRows>(
    trees: &[ObliviousTree],
    all_fast_numerical: bool,
    matrix: &M,
    chunk_start: usize,
    chunk: &mut [u32],
    earliest_err_row: &AtomicUsize,
    simd_mode: PredictSimdMode,
) {
    let num_trees = trees.len();
    let chunk_rows = chunk.len() / num_trees;
    if chunk_rows == 0 {
        return;
    }
    if all_fast_numerical {
        #[cfg(target_arch = "x86_64")]
        if simd_mode.has_avx512() {
            if let Some((data, n_cols)) = matrix.row_major_f32()
                && n_cols <= predict_avx512::AVX512_MAX_GATHER_COLS
            {
                let chunk_has_nan = predict_avx512::slice_has_nan_f32(
                    &data[chunk_start * n_cols..(chunk_start + chunk_rows) * n_cols],
                );
                let row_bytes = n_cols
                    .saturating_mul(4)
                    .saturating_add(num_trees.saturating_mul(4))
                    .max(1);
                let sub_tile = ((24 * 1024) / row_bytes).clamp(32, 256) & !15;
                let mut block_arrs = [[ObliviousTreeF32::empty(); 16]; 2];
                let mut block_lens = [0usize; 2];
                let mut block_depths = [0usize; 2];
                let mut block_dr = [false; 2];

                let mut t_block = 0usize;
                while t_block < num_trees {
                    let block_trees = (num_trees - t_block).min(32);
                    let mut n_groups = 0usize;
                    let mut local_off = 0usize;
                    while local_off < block_trees {
                        let g_len = (block_trees - local_off).min(16);
                        let mut any_dr = false;
                        let first_depth = trees[t_block + local_off].depth();
                        let mut uniform_depth = if (1..=8).contains(&first_depth) {
                            first_depth
                        } else {
                            0
                        };
                        for b in 0..g_len {
                            let tree = &trees[t_block + local_off + b];
                            block_arrs[n_groups][b].load_from_oblivious(tree);
                            any_dr |= block_arrs[n_groups][b].any_default_right;
                            if tree.depth() != uniform_depth {
                                uniform_depth = 0;
                            }
                        }
                        block_lens[n_groups] = g_len;
                        block_depths[n_groups] = uniform_depth;
                        block_dr[n_groups] = any_dr && chunk_has_nan;
                        n_groups += 1;
                        local_off += g_len;
                    }

                    let mut r_off = 0usize;
                    while r_off < chunk_rows {
                        let r_len = (chunk_rows - r_off).min(sub_tile);
                        let sub_leaves = &mut chunk[r_off * num_trees..(r_off + r_len) * num_trees];
                        for g in 0..n_groups {
                            predict_avx512::eval_rm_leaf_batch_oblivious(
                                &block_arrs[g],
                                block_lens[g],
                                block_depths[g],
                                block_dr[g],
                                data,
                                n_cols,
                                chunk_start + r_off,
                                sub_leaves,
                                num_trees,
                                t_block + g * 16,
                            );
                        }
                        r_off += r_len;
                    }
                    t_block += block_trees;
                }
                return;
            }
            if matrix.col_major_f32_col(0).is_some() {
                let row_bytes = num_trees.saturating_mul(4).max(1);
                let sub_tile = ((24 * 1024) / row_bytes).clamp(32, 256) & !15;
                let mut block_arrs = [[ObliviousTreeF32::empty(); 16]; 2];
                let mut block_lens = [0usize; 2];
                let mut block_depths = [0usize; 2];
                let mut block_dr = [false; 2];

                let mut t_block = 0usize;
                while t_block < num_trees {
                    let block_trees = (num_trees - t_block).min(32);
                    let mut n_groups = 0usize;
                    let mut local_off = 0usize;
                    while local_off < block_trees {
                        let g_len = (block_trees - local_off).min(16);
                        let mut any_dr = false;
                        let first_depth = trees[t_block + local_off].depth();
                        let mut uniform_depth = if (1..=8).contains(&first_depth) {
                            first_depth
                        } else {
                            0
                        };
                        for b in 0..g_len {
                            let tree = &trees[t_block + local_off + b];
                            block_arrs[n_groups][b].load_from_oblivious(tree);
                            any_dr |= block_arrs[n_groups][b].any_default_right;
                            if tree.depth() != uniform_depth {
                                uniform_depth = 0;
                            }
                        }
                        block_lens[n_groups] = g_len;
                        block_depths[n_groups] = uniform_depth;
                        block_dr[n_groups] = any_dr;
                        n_groups += 1;
                        local_off += g_len;
                    }

                    let mut r_off = 0usize;
                    while r_off < chunk_rows {
                        let r_len = (chunk_rows - r_off).min(sub_tile);
                        let sub_leaves = &mut chunk[r_off * num_trees..(r_off + r_len) * num_trees];
                        for g in 0..n_groups {
                            predict_avx512::eval_cm_leaf_batch_oblivious(
                                &block_arrs[g],
                                block_lens[g],
                                block_depths[g],
                                block_dr[g],
                                matrix,
                                chunk_start + r_off,
                                sub_leaves,
                                num_trees,
                                t_block + g * 16,
                            );
                        }
                        r_off += r_len;
                    }
                    t_block += block_trees;
                }
                return;
            }
        }

        #[cfg(target_arch = "x86_64")]
        if simd_mode.has_avx2() {
            if let Some((data, n_cols)) = matrix.row_major_f32()
                && n_cols <= (i32::MAX as usize) / 8
            {
                // 2D L1d cache tiling: preload up to 32 `ObliviousTreeF32` descriptors (4 KiB)
                // once per worker chunk, then sweep L1d-resident `sub_tile` row blocks (~24 KiB
                // for features + leaf IDs) across 8-tree AVX2 transpose groups so every input and
                // output cache line is read/written once without multi-pass RFO amplification.
                let chunk_has_nan = avx2_array_f32::slice_has_nan_f32(
                    &data[chunk_start * n_cols..(chunk_start + chunk_rows) * n_cols],
                );
                let row_bytes = n_cols
                    .saturating_mul(4)
                    .saturating_add(num_trees.saturating_mul(4))
                    .max(1);
                let sub_tile = ((24 * 1024) / row_bytes).clamp(32, 256) & !15;
                let mut block_arrs = [[ObliviousTreeF32::empty(); 8]; 4];
                let mut block_lens = [0usize; 4];
                let mut block_depths = [0usize; 4];
                let mut block_dr = [false; 4];

                let mut t_block = 0usize;
                while t_block < num_trees {
                    let block_trees = (num_trees - t_block).min(32);
                    let mut n_groups = 0usize;
                    let mut local_off = 0usize;
                    while local_off < block_trees {
                        let g_len = (block_trees - local_off).min(8);
                        let mut any_dr = false;
                        let first_depth = trees[t_block + local_off].depth();
                        let mut uniform_depth = if (1..=8).contains(&first_depth) {
                            first_depth
                        } else {
                            0
                        };
                        for b in 0..g_len {
                            let tree = &trees[t_block + local_off + b];
                            block_arrs[n_groups][b].load_from_oblivious(tree);
                            any_dr |= block_arrs[n_groups][b].any_default_right;
                            if tree.depth() != uniform_depth {
                                uniform_depth = 0;
                            }
                        }
                        block_lens[n_groups] = g_len;
                        block_depths[n_groups] = uniform_depth;
                        block_dr[n_groups] = any_dr && chunk_has_nan;
                        n_groups += 1;
                        local_off += g_len;
                    }

                    let mut r_off = 0usize;
                    while r_off < chunk_rows {
                        let r_len = (chunk_rows - r_off).min(sub_tile);
                        let sub_leaves = &mut chunk[r_off * num_trees..(r_off + r_len) * num_trees];
                        for g in 0..n_groups {
                            avx2_oblivious_f32::eval_rm_leaf_batch(
                                &block_arrs[g],
                                block_lens[g],
                                block_depths[g],
                                block_dr[g],
                                data,
                                n_cols,
                                chunk_start + r_off,
                                sub_leaves,
                                num_trees,
                                t_block + g * 8,
                            );
                        }
                        r_off += r_len;
                    }
                    t_block += block_trees;
                }
                return;
            }
            if matrix.col_major_f32_col(0).is_some() {
                let row_bytes = num_trees.saturating_mul(4).max(1);
                let sub_tile = ((24 * 1024) / row_bytes).clamp(32, 256) & !15;
                let mut block_arrs = [[ObliviousTreeF32::empty(); 8]; 4];
                let mut block_lens = [0usize; 4];
                let mut block_depths = [0usize; 4];
                let mut block_dr = [false; 4];

                let mut t_block = 0usize;
                while t_block < num_trees {
                    let block_trees = (num_trees - t_block).min(32);
                    let mut n_groups = 0usize;
                    let mut local_off = 0usize;
                    while local_off < block_trees {
                        let g_len = (block_trees - local_off).min(8);
                        let mut any_dr = false;
                        let first_depth = trees[t_block + local_off].depth();
                        let mut uniform_depth = if (1..=8).contains(&first_depth) {
                            first_depth
                        } else {
                            0
                        };
                        for b in 0..g_len {
                            let tree = &trees[t_block + local_off + b];
                            block_arrs[n_groups][b].load_from_oblivious(tree);
                            any_dr |= block_arrs[n_groups][b].any_default_right;
                            if tree.depth() != uniform_depth {
                                uniform_depth = 0;
                            }
                        }
                        block_lens[n_groups] = g_len;
                        block_depths[n_groups] = uniform_depth;
                        block_dr[n_groups] = any_dr;
                        n_groups += 1;
                        local_off += g_len;
                    }

                    let mut r_off = 0usize;
                    while r_off < chunk_rows {
                        let r_len = (chunk_rows - r_off).min(sub_tile);
                        let sub_leaves = &mut chunk[r_off * num_trees..(r_off + r_len) * num_trees];
                        for g in 0..n_groups {
                            avx2_oblivious_f32::eval_cm_leaf_batch(
                                &block_arrs[g],
                                block_lens[g],
                                block_depths[g],
                                block_dr[g],
                                matrix,
                                chunk_start + r_off,
                                sub_leaves,
                                num_trees,
                                t_block + g * 8,
                            );
                        }
                        r_off += r_len;
                    }
                    t_block += block_trees;
                }
                return;
            }
        }

        // Portable fallback (`f64`, `Csr`, non-AVX2): 8-tree batched 8-row evaluation writing
        // contiguous per-row slices into `chunk`.
        assert!(
            chunk_start
                .checked_add(chunk_rows)
                .is_some_and(|end| end <= matrix.n_rows()),
            "validated oblivious leaf-matrix row bounds violated"
        );
        for tree in trees {
            if !tree.splits().is_empty() {
                assert!(
                    tree.n_features() <= matrix.feature_cols(),
                    "validated oblivious leaf-matrix feature bounds violated"
                );
            }
        }
        let mut buf = [[0u32; 8]; 8];
        let mut t_off = 0usize;
        while t_off < num_trees {
            let batch_len = (num_trees - t_off).min(8);
            let mut lr = 0usize;
            while lr + 8 <= chunk_rows {
                // SAFETY: Upfront `assert!` proves `chunk_start + lr + 8 <= matrix.n_rows()`.
                let rows = unsafe { matrix.fast_rows8(chunk_start + lr) };
                for b in 0..batch_len {
                    let splits = trees[t_off + b].splits();
                    if splits.is_empty() {
                        for row_buf in &mut buf {
                            row_buf[b] = 0;
                        }
                    } else {
                        // SAFETY: Upfront `assert!` proves `tree.n_features() <= matrix.feature_cols()`.
                        let lids = unsafe { eval_oblivious_fast_8(splits, rows) };
                        for (row_buf, lid) in buf.iter_mut().zip(lids) {
                            row_buf[b] = lid;
                        }
                    }
                }
                for (lane, row_buf) in buf.iter().enumerate() {
                    let off = (lr + lane) * num_trees + t_off;
                    chunk[off..off + batch_len].copy_from_slice(&row_buf[..batch_len]);
                }
                lr += 8;
            }
            while lr < chunk_rows {
                let row = matrix.row(chunk_start + lr);
                let off = lr * num_trees + t_off;
                for b in 0..batch_len {
                    let tree = &trees[t_off + b];
                    chunk[off + b] = if tree.splits().is_empty() {
                        0
                    } else {
                        eval_oblivious_numerical_leaf_1(tree, row)
                    };
                }
                lr += 1;
            }
            t_off += batch_len;
        }
        return;
    }

    for lr in 0..chunk_rows {
        let gr = chunk_start + lr;
        if gr >= earliest_err_row.load(Ordering::Relaxed) {
            break;
        }
        let row = matrix.row(gr);
        let row_out = &mut chunk[lr * num_trees..(lr + 1) * num_trees];
        for (t_col, tree) in trees.iter().enumerate() {
            match eval_oblivious_general_leaf(tree, row) {
                Ok(lid) => row_out[t_col] = lid,
                Err(_) => {
                    earliest_err_row.fetch_min(gr, Ordering::Relaxed);
                    return;
                }
            }
        }
    }
}

impl FlatTree {
    /// Predicts the leaf value for a single `f32` feature row on a scalar (`leaf_vector_dim == 1`)
    /// tree.
    ///
    /// Rejects vector-leaf trees (`leaf_vector_dim > 1`) and row length mismatches with
    /// [`ArborError::ShapeMismatch`], `±inf` anywhere in `row` with [`ArborError::InvalidFloat`],
    /// and non-integer finite values reaching a categorical split with [`ArborError::InvalidData`].
    pub fn predict_row_f32(&self, row: &[f32]) -> Result<f64> {
        const CTX: &str = "FlatTree::predict_row_f32";
        if self.leaf_vector_dim() != 1 {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: 1,
                actual: self.leaf_vector_dim() as usize,
            });
        }
        validate_slice_no_inf(row, self.n_features(), CTX)?;
        let leaf =
            eval_tree_general_leaf(self, row).map_err(|(feat, val)| ArborError::InvalidData {
                context: CTX,
                reason: format!("categorical feature {feat} requires an integer value, got {val}"),
            })?;
        Ok(leaf.leaf_value())
    }

    /// Predicts the leaf value for a single `f64` feature row on a scalar (`leaf_vector_dim == 1`)
    /// tree.
    ///
    /// Rejects vector-leaf trees (`leaf_vector_dim > 1`) and row length mismatches with
    /// [`ArborError::ShapeMismatch`], `±inf` anywhere in `row` with [`ArborError::InvalidFloat`],
    /// and non-integer finite values reaching a categorical split with [`ArborError::InvalidData`].
    pub fn predict_row_f64(&self, row: &[f64]) -> Result<f64> {
        const CTX: &str = "FlatTree::predict_row_f64";
        if self.leaf_vector_dim() != 1 {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: 1,
                actual: self.leaf_vector_dim() as usize,
            });
        }
        validate_slice_no_inf(row, self.n_features(), CTX)?;
        let leaf =
            eval_tree_general_leaf(self, row).map_err(|(feat, val)| ArborError::InvalidData {
                context: CTX,
                reason: format!("categorical feature {feat} requires an integer value, got {val}"),
            })?;
        Ok(leaf.leaf_value())
    }

    /// Predicts the leaf output vector (`len == leaf_vector_dim()`) for a single `f32` row into
    /// `out` (supporting both scalar `leaf_vector_dim == 1` and vector-leaf `leaf_vector_dim >= 2`).
    pub fn predict_row_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
        const CTX: &str = "FlatTree::predict_row_f32_into";
        let dim = self.leaf_vector_dim() as usize;
        if out.len() != dim {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: dim,
                actual: out.len(),
            });
        }
        validate_slice_no_inf(row, self.n_features(), CTX)?;
        let leaf =
            eval_tree_general_leaf(self, row).map_err(|(feat, val)| ArborError::InvalidData {
                context: CTX,
                reason: format!("categorical feature {feat} requires an integer value, got {val}"),
            })?;
        let vals = self
            .leaf_value_slice(leaf.leaf_id())
            .expect("validated leaf_id out of bounds");
        out.copy_from_slice(vals);
        Ok(())
    }

    /// Predicts the leaf output vector (`len == leaf_vector_dim()`) for a single `f64` row into
    /// `out` (supporting both scalar `leaf_vector_dim == 1` and vector-leaf `leaf_vector_dim >= 2`).
    pub fn predict_row_f64_into(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        const CTX: &str = "FlatTree::predict_row_f64_into";
        let dim = self.leaf_vector_dim() as usize;
        if out.len() != dim {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: dim,
                actual: out.len(),
            });
        }
        validate_slice_no_inf(row, self.n_features(), CTX)?;
        let leaf =
            eval_tree_general_leaf(self, row).map_err(|(feat, val)| ArborError::InvalidData {
                context: CTX,
                reason: format!("categorical feature {feat} requires an integer value, got {val}"),
            })?;
        let vals = self
            .leaf_value_slice(leaf.leaf_id())
            .expect("validated leaf_id out of bounds");
        out.copy_from_slice(vals);
        Ok(())
    }

    /// Returns the dense leaf identifier (`0..self.num_leaves()`) reached by a single `f32` row.
    pub fn predict_leaf_f32(&self, row: &[f32]) -> Result<u32> {
        const CTX: &str = "FlatTree::predict_leaf_f32";
        validate_slice_no_inf(row, self.n_features(), CTX)?;
        let leaf =
            eval_tree_general_leaf(self, row).map_err(|(feat, val)| ArborError::InvalidData {
                context: CTX,
                reason: format!("categorical feature {feat} requires an integer value, got {val}"),
            })?;
        Ok(leaf.leaf_id())
    }

    /// Returns the dense leaf identifier (`0..self.num_leaves()`) reached by a single `f64` row.
    pub fn predict_leaf_f64(&self, row: &[f64]) -> Result<u32> {
        const CTX: &str = "FlatTree::predict_leaf_f64";
        validate_slice_no_inf(row, self.n_features(), CTX)?;
        let leaf =
            eval_tree_general_leaf(self, row).map_err(|(feat, val)| ArborError::InvalidData {
                context: CTX,
                reason: format!("categorical feature {feat} requires an integer value, got {val}"),
            })?;
        Ok(leaf.leaf_id())
    }

    #[inline]
    fn visit_validated_leaf_matrix_seq<M: MatrixRows, F: FnMut(usize, u32)>(
        &self,
        matrix: &M,
        context: &'static str,
        mut visit: F,
    ) -> Result<()> {
        let n_rows = matrix.n_rows();
        let nodes = self.nodes();
        if self.is_fast_numerical() {
            if self.max_depth() == 0 {
                let leaf_id = nodes[0].leaf_id();
                for r in 0..n_rows {
                    visit(r, leaf_id);
                }
                return Ok(());
            }
            match tree_num_cmp_mode(self) {
                NUM_CMP_LE => {
                    for r in 0..n_rows {
                        let leaf = finish_numerical_leaf_from_idx::<NUM_CMP_LE, _>(
                            nodes,
                            0,
                            matrix.row(r),
                        );
                        visit(r, leaf.leaf_id());
                    }
                }
                NUM_CMP_LT => {
                    for r in 0..n_rows {
                        let leaf = finish_numerical_leaf_from_idx::<NUM_CMP_LT, _>(
                            nodes,
                            0,
                            matrix.row(r),
                        );
                        visit(r, leaf.leaf_id());
                    }
                }
                _ => {
                    for r in 0..n_rows {
                        let leaf = finish_numerical_leaf_from_idx::<NUM_CMP_MIXED, _>(
                            nodes,
                            0,
                            matrix.row(r),
                        );
                        visit(r, leaf.leaf_id());
                    }
                }
            }
            return Ok(());
        }
        for r in 0..n_rows {
            let leaf = eval_tree_general_leaf(self, matrix.row(r)).map_err(|(feat, val)| {
                ArborError::InvalidData {
                    context,
                    reason: format!(
                        "categorical feature {feat} at row {r} requires an integer value, got {val}"
                    ),
                }
            })?;
            visit(r, leaf.leaf_id());
        }
        Ok(())
    }

    fn visit_validated_leaf_block_seq<F: FnMut(usize, u32)>(
        &self,
        view: RowBlockView<'_>,
        context: &'static str,
        visit: F,
    ) -> Result<()> {
        match view {
            RowBlockView::RowMajorF32(v) => {
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.visit_validated_leaf_matrix_seq(&src, context, visit)
            }
            RowBlockView::RowMajorF64(v) => {
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.visit_validated_leaf_matrix_seq(&src, context, visit)
            }
            RowBlockView::ColMajorF32(v) => {
                if let Some(data) = v.contiguous_data() {
                    let src = ColMajorContigSource {
                        data,
                        n_rows: v.n_rows(),
                        n_cols: v.n_cols(),
                    };
                    self.visit_validated_leaf_matrix_seq(&src, context, visit)
                } else {
                    let src = ColMajorStridedSource { view: v };
                    self.visit_validated_leaf_matrix_seq(&src, context, visit)
                }
            }
            RowBlockView::ColMajorF64(v) => {
                if let Some(data) = v.contiguous_data() {
                    let src = ColMajorContigSource {
                        data,
                        n_rows: v.n_rows(),
                        n_cols: v.n_cols(),
                    };
                    self.visit_validated_leaf_matrix_seq(&src, context, visit)
                } else {
                    let src = ColMajorStridedSource { view: v };
                    self.visit_validated_leaf_matrix_seq(&src, context, visit)
                }
            }
            RowBlockView::CsrF32(v) => {
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.visit_validated_leaf_matrix_seq(&src, context, visit)
            }
            RowBlockView::CsrF64(v) => {
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.visit_validated_leaf_matrix_seq(&src, context, visit)
            }
        }
    }

    /// Routes every row of `view` (`RowMajor`, contiguous or strided `ColMajor`, or `Csr`; `f32`
    /// or `f64`) to its dense leaf identifier (`0..self.num_leaves()`) and writes the result into
    /// `out` (`out.len() == view.n_rows()`) directly on the calling thread.
    ///
    /// Executes with zero [`ThreadPool`], zero row-packing, and zero heap allocations while
    /// strictly excluding column-major stride padding. Rejects feature-count or output-length
    /// mismatches with [`ArborError::ShapeMismatch`], `±inf` anywhere in the logical view with
    /// [`ArborError::InvalidFloat`] (leaving `out` untouched), and non-integer finite values
    /// reaching a categorical split with [`ArborError::InvalidData`].
    pub fn predict_leaf_block_seq_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "FlatTree::predict_leaf_block_seq_into";
        if view.n_cols() != self.n_features() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features(),
                actual: view.n_cols(),
            });
        }
        let n_rows = view.n_rows();
        if out.len() != n_rows {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: n_rows,
                actual: out.len(),
            });
        }
        validate_row_block_no_inf(view, None, CTX)?;
        let out = &mut out[..n_rows];
        self.visit_validated_leaf_block_seq(view, CTX, |r, leaf_id| {
            out[r] = leaf_id;
        })
    }

    /// Routes every row of `view` (`RowMajor`, contiguous or strided `ColMajor`, or `Csr`; `f32`
    /// or `f64`) to its dense leaf identifier (`0..self.num_leaves()`) on the calling thread,
    /// invoking `visitor(row_idx, leaf_id)` in ascending row order `0..view.n_rows()`.
    ///
    /// Executes with zero [`ThreadPool`], zero row-packing, and zero heap allocations while
    /// strictly excluding column-major stride padding. Validates feature count and absence of
    /// `±inf` upfront before invoking `visitor`.
    pub fn visit_leaf_block_seq<F>(&self, view: RowBlockView<'_>, visitor: F) -> Result<()>
    where
        F: FnMut(usize, u32),
    {
        const CTX: &str = "FlatTree::visit_leaf_block_seq";
        if view.n_cols() != self.n_features() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features(),
                actual: view.n_cols(),
            });
        }
        validate_row_block_no_inf(view, None, CTX)?;
        self.visit_validated_leaf_block_seq(view, CTX, visitor)
    }
}

impl ObliviousTree {
    /// Returns the MSB-first leaf identifier (`0..self.num_leaves()`) reached by a single `f32` row.
    pub fn predict_leaf_f32(&self, row: &[f32]) -> Result<u32> {
        const CTX: &str = "ObliviousTree::predict_leaf_f32";
        validate_slice_no_inf(row, self.n_features(), CTX)?;
        if self.is_fast_numerical() {
            Ok(eval_oblivious_numerical_leaf_1(self, row))
        } else {
            eval_oblivious_general_leaf(self, row).map_err(|(feat, val)| ArborError::InvalidData {
                context: CTX,
                reason: format!("categorical feature {feat} requires an integer value, got {val}"),
            })
        }
    }

    /// Returns the MSB-first leaf identifier (`0..self.num_leaves()`) reached by a single `f64` row.
    pub fn predict_leaf_f64(&self, row: &[f64]) -> Result<u32> {
        const CTX: &str = "ObliviousTree::predict_leaf_f64";
        validate_slice_no_inf(row, self.n_features(), CTX)?;
        if self.is_fast_numerical() {
            Ok(eval_oblivious_numerical_leaf_1(self, row))
        } else {
            eval_oblivious_general_leaf(self, row).map_err(|(feat, val)| ArborError::InvalidData {
                context: CTX,
                reason: format!("categorical feature {feat} requires an integer value, got {val}"),
            })
        }
    }

    /// Predicts the leaf value for a single `f32` row on a scalar (`leaf_vector_dim == 1`)
    /// oblivious tree.
    pub fn predict_row_f32(&self, row: &[f32]) -> Result<f64> {
        const CTX: &str = "ObliviousTree::predict_row_f32";
        if self.leaf_vector_dim() != 1 {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: 1,
                actual: self.leaf_vector_dim() as usize,
            });
        }
        let lid = self.predict_leaf_f32(row)?;
        Ok(self.leaf_values()[lid as usize])
    }

    /// Predicts the leaf value for a single `f64` row on a scalar (`leaf_vector_dim == 1`)
    /// oblivious tree.
    pub fn predict_row_f64(&self, row: &[f64]) -> Result<f64> {
        const CTX: &str = "ObliviousTree::predict_row_f64";
        if self.leaf_vector_dim() != 1 {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: 1,
                actual: self.leaf_vector_dim() as usize,
            });
        }
        let lid = self.predict_leaf_f64(row)?;
        Ok(self.leaf_values()[lid as usize])
    }

    /// Predicts the leaf output vector (`len == leaf_vector_dim()`) for a single `f32` row into
    /// `out` (supporting both scalar and vector-leaf oblivious trees).
    pub fn predict_row_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
        const CTX: &str = "ObliviousTree::predict_row_f32_into";
        let dim = self.leaf_vector_dim() as usize;
        if out.len() != dim {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: dim,
                actual: out.len(),
            });
        }
        validate_slice_no_inf(row, self.n_features(), CTX)?;
        let lid = if self.is_fast_numerical() {
            eval_oblivious_numerical_leaf_1(self, row)
        } else {
            eval_oblivious_general_leaf(self, row).map_err(|(feat, val)| {
                ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "categorical feature {feat} requires an integer value, got {val}"
                    ),
                }
            })?
        };
        let vals = self
            .leaf_value_slice(lid)
            .expect("validated oblivious leaf_id out of bounds");
        out.copy_from_slice(vals);
        Ok(())
    }

    /// Predicts the leaf output vector (`len == leaf_vector_dim()`) for a single `f64` row into
    /// `out` (supporting both scalar and vector-leaf oblivious trees).
    pub fn predict_row_f64_into(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        const CTX: &str = "ObliviousTree::predict_row_f64_into";
        let dim = self.leaf_vector_dim() as usize;
        if out.len() != dim {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: dim,
                actual: out.len(),
            });
        }
        validate_slice_no_inf(row, self.n_features(), CTX)?;
        let lid = if self.is_fast_numerical() {
            eval_oblivious_numerical_leaf_1(self, row)
        } else {
            eval_oblivious_general_leaf(self, row).map_err(|(feat, val)| {
                ArborError::InvalidData {
                    context: CTX,
                    reason: format!(
                        "categorical feature {feat} requires an integer value, got {val}"
                    ),
                }
            })?
        };
        let vals = self
            .leaf_value_slice(lid)
            .expect("validated oblivious leaf_id out of bounds");
        out.copy_from_slice(vals);
        Ok(())
    }

    #[inline]
    fn visit_validated_leaf_matrix_seq<M: MatrixRows, F: FnMut(usize, u32)>(
        &self,
        matrix: &M,
        context: &'static str,
        mut visit: F,
    ) -> Result<()> {
        let n_rows = matrix.n_rows();
        if self.is_fast_numerical() {
            if self.depth() == 0 {
                for r in 0..n_rows {
                    visit(r, 0);
                }
                return Ok(());
            }
            for r in 0..n_rows {
                visit(r, eval_oblivious_numerical_leaf_1(self, matrix.row(r)));
            }
            return Ok(());
        }
        for r in 0..n_rows {
            let lid = eval_oblivious_general_leaf(self, matrix.row(r)).map_err(|(feat, val)| {
                ArborError::InvalidData {
                    context,
                    reason: format!(
                        "categorical feature {feat} at row {r} requires an integer value, got {val}"
                    ),
                }
            })?;
            visit(r, lid);
        }
        Ok(())
    }

    fn visit_validated_leaf_block_seq<F: FnMut(usize, u32)>(
        &self,
        view: RowBlockView<'_>,
        context: &'static str,
        visit: F,
    ) -> Result<()> {
        match view {
            RowBlockView::RowMajorF32(v) => {
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.visit_validated_leaf_matrix_seq(&src, context, visit)
            }
            RowBlockView::RowMajorF64(v) => {
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.visit_validated_leaf_matrix_seq(&src, context, visit)
            }
            RowBlockView::ColMajorF32(v) => {
                if let Some(data) = v.contiguous_data() {
                    let src = ColMajorContigSource {
                        data,
                        n_rows: v.n_rows(),
                        n_cols: v.n_cols(),
                    };
                    self.visit_validated_leaf_matrix_seq(&src, context, visit)
                } else {
                    let src = ColMajorStridedSource { view: v };
                    self.visit_validated_leaf_matrix_seq(&src, context, visit)
                }
            }
            RowBlockView::ColMajorF64(v) => {
                if let Some(data) = v.contiguous_data() {
                    let src = ColMajorContigSource {
                        data,
                        n_rows: v.n_rows(),
                        n_cols: v.n_cols(),
                    };
                    self.visit_validated_leaf_matrix_seq(&src, context, visit)
                } else {
                    let src = ColMajorStridedSource { view: v };
                    self.visit_validated_leaf_matrix_seq(&src, context, visit)
                }
            }
            RowBlockView::CsrF32(v) => {
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.visit_validated_leaf_matrix_seq(&src, context, visit)
            }
            RowBlockView::CsrF64(v) => {
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.visit_validated_leaf_matrix_seq(&src, context, visit)
            }
        }
    }

    /// Routes every row of `view` to its MSB-first leaf identifier (`0..self.num_leaves()`) and
    /// writes the result into `out` (`out.len() == view.n_rows()`) on the calling thread.
    pub fn predict_leaf_block_seq_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [u32],
    ) -> Result<()> {
        const CTX: &str = "ObliviousTree::predict_leaf_block_seq_into";
        if view.n_cols() != self.n_features() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features(),
                actual: view.n_cols(),
            });
        }
        let n_rows = view.n_rows();
        if out.len() != n_rows {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: n_rows,
                actual: out.len(),
            });
        }
        validate_row_block_no_inf(view, None, CTX)?;
        let out = &mut out[..n_rows];
        self.visit_validated_leaf_block_seq(view, CTX, |r, leaf_id| {
            out[r] = leaf_id;
        })
    }

    /// Routes every row of `view` to its MSB-first leaf identifier (`0..self.num_leaves()`) on
    /// the calling thread, invoking `visitor(row_idx, leaf_id)` in ascending row order.
    pub fn visit_leaf_block_seq<F>(&self, view: RowBlockView<'_>, visitor: F) -> Result<()>
    where
        F: FnMut(usize, u32),
    {
        const CTX: &str = "ObliviousTree::visit_leaf_block_seq";
        if view.n_cols() != self.n_features() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features(),
                actual: view.n_cols(),
            });
        }
        validate_row_block_no_inf(view, None, CTX)?;
        self.visit_validated_leaf_block_seq(view, CTX, visitor)
    }
}

impl TreeEnsemble {
    #[inline]
    fn eval_single_row_raw_scalar<T: FloatElement>(
        &self,
        row: &[T],
        context: &'static str,
    ) -> Result<f64> {
        if self.num_outputs() != 1 {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: 1,
                actual: self.num_outputs(),
            });
        }
        validate_slice_no_inf(row, self.n_features(), context)?;
        let mut acc = self.base_scores()[0];
        match self.tree_storage() {
            EnsembleTrees::Flat(trees) => {
                if self.is_fast_numerical() {
                    for tree in trees {
                        acc += eval_tree_numerical_1_auto(tree, row);
                    }
                } else {
                    for tree in trees {
                        let leaf = eval_tree_general_leaf(tree, row).map_err(|(feat, val)| {
                            ArborError::InvalidData {
                                context,
                                reason: format!(
                                    "categorical feature {feat} requires an integer value, got {val}"
                                ),
                            }
                        })?;
                        acc += leaf.leaf_value();
                    }
                }
            }
            EnsembleTrees::Oblivious(trees) => {
                if self.is_fast_numerical() {
                    for tree in trees {
                        let lid = eval_oblivious_numerical_leaf_1(tree, row) as usize;
                        acc += tree.leaf_values()[lid];
                    }
                } else {
                    for tree in trees {
                        let lid = eval_oblivious_general_leaf(tree, row).map_err(
                            |(feat, val)| ArborError::InvalidData {
                                context,
                                reason: format!(
                                    "categorical feature {feat} requires an integer value, got {val}"
                                ),
                            },
                        )? as usize;
                        acc += tree.leaf_values()[lid];
                    }
                }
            }
        }
        Ok(acc)
    }

    #[inline]
    fn eval_single_row_into<T: FloatElement>(
        &self,
        row: &[T],
        raw_margin: bool,
        out: &mut [f64],
        context: &'static str,
    ) -> Result<()> {
        let num_outputs = self.num_outputs();
        if out.len() != num_outputs {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: num_outputs,
                actual: out.len(),
            });
        }
        validate_slice_no_inf(row, self.n_features(), context)?;
        out.copy_from_slice(self.base_scores());
        let is_vector = self.leaf_vector_dim() > 1;
        match self.tree_storage() {
            EnsembleTrees::Flat(trees) => {
                if !is_vector {
                    if self.is_fast_numerical() {
                        for (tree_idx, tree) in trees.iter().enumerate() {
                            out[tree_idx % num_outputs] += eval_tree_numerical_1_auto(tree, row);
                        }
                    } else {
                        for (tree_idx, tree) in trees.iter().enumerate() {
                            let leaf = eval_tree_general_leaf(tree, row).map_err(|(feat, val)| {
                                ArborError::InvalidData {
                                    context,
                                    reason: format!(
                                        "categorical feature {feat} requires an integer value, got {val}"
                                    ),
                                }
                            })?;
                            out[tree_idx % num_outputs] += leaf.leaf_value();
                        }
                    }
                } else if self.is_fast_numerical() {
                    for tree in trees {
                        let lid = if tree.max_depth() == 0 {
                            tree.nodes()[0].leaf_id()
                        } else {
                            let nodes = tree.nodes();
                            match tree_num_cmp_mode(tree) {
                                NUM_CMP_LE => {
                                    finish_numerical_leaf_from_idx::<NUM_CMP_LE, _>(nodes, 0, row)
                                        .leaf_id()
                                }
                                NUM_CMP_LT => {
                                    finish_numerical_leaf_from_idx::<NUM_CMP_LT, _>(nodes, 0, row)
                                        .leaf_id()
                                }
                                _ => finish_numerical_leaf_from_idx::<NUM_CMP_MIXED, _>(
                                    nodes, 0, row,
                                )
                                .leaf_id(),
                            }
                        };
                        let tree_probs = tree
                            .leaf_values()
                            .expect("vector-leaf FlatTree must carry leaf_values slab");
                        acc_shared_probs_1(out, lid, tree_probs, num_outputs);
                    }
                } else {
                    for tree in trees {
                        let leaf = eval_tree_general_leaf(tree, row).map_err(|(feat, val)| {
                            ArborError::InvalidData {
                                context,
                                reason: format!(
                                    "categorical feature {feat} requires an integer value, got {val}"
                                ),
                            }
                        })?;
                        let tree_probs = tree
                            .leaf_values()
                            .expect("vector-leaf FlatTree must carry leaf_values slab");
                        acc_shared_probs_1(out, leaf.leaf_id(), tree_probs, num_outputs);
                    }
                }
            }
            EnsembleTrees::Oblivious(trees) => {
                if !is_vector {
                    if self.is_fast_numerical() {
                        for (tree_idx, tree) in trees.iter().enumerate() {
                            let lid = eval_oblivious_numerical_leaf_1(tree, row) as usize;
                            out[tree_idx % num_outputs] += tree.leaf_values()[lid];
                        }
                    } else {
                        for (tree_idx, tree) in trees.iter().enumerate() {
                            let lid = eval_oblivious_general_leaf(tree, row).map_err(
                                |(feat, val)| ArborError::InvalidData {
                                    context,
                                    reason: format!(
                                        "categorical feature {feat} requires an integer value, got {val}"
                                    ),
                                },
                            )? as usize;
                            out[tree_idx % num_outputs] += tree.leaf_values()[lid];
                        }
                    }
                } else if self.is_fast_numerical() {
                    for tree in trees {
                        let lid = eval_oblivious_numerical_leaf_1(tree, row);
                        acc_shared_probs_1(out, lid, tree.leaf_values(), num_outputs);
                    }
                } else {
                    for tree in trees {
                        let lid = eval_oblivious_general_leaf(tree, row).map_err(
                            |(feat, val)| ArborError::InvalidData {
                                context,
                                reason: format!(
                                    "categorical feature {feat} requires an integer value, got {val}"
                                ),
                            },
                        )?;
                        acc_shared_probs_1(out, lid, tree.leaf_values(), num_outputs);
                    }
                }
            }
        }
        if !raw_margin {
            apply_post_transform_row(self.post_transform(), out);
        }
        Ok(())
    }

    /// Predicts the raw additive margin for a single `f32` row on a single-output ensemble.
    pub fn predict_row_raw_f32(&self, row: &[f32]) -> Result<f64> {
        self.eval_single_row_raw_scalar(row, "TreeEnsemble::predict_row_raw_f32")
    }

    /// Predicts the raw additive margin for a single `f64` row on a single-output ensemble.
    pub fn predict_row_raw_f64(&self, row: &[f64]) -> Result<f64> {
        self.eval_single_row_raw_scalar(row, "TreeEnsemble::predict_row_raw_f64")
    }

    /// Predicts the post-transformed output for a single `f32` row on a single-output ensemble.
    pub fn predict_row_f32(&self, row: &[f32]) -> Result<f64> {
        let raw = self.eval_single_row_raw_scalar(row, "TreeEnsemble::predict_row_f32")?;
        Ok(match self.post_transform() {
            PostTransform::Identity => raw,
            PostTransform::Sigmoid => sigmoid_f64(raw),
            PostTransform::Exp => exp_link_f64(raw),
            PostTransform::Softmax => raw,
        })
    }

    /// Predicts the post-transformed output for a single `f64` row on a single-output ensemble.
    pub fn predict_row_f64(&self, row: &[f64]) -> Result<f64> {
        let raw = self.eval_single_row_raw_scalar(row, "TreeEnsemble::predict_row_f64")?;
        Ok(match self.post_transform() {
            PostTransform::Identity => raw,
            PostTransform::Sigmoid => sigmoid_f64(raw),
            PostTransform::Exp => exp_link_f64(raw),
            PostTransform::Softmax => raw,
        })
    }

    /// Predicts raw additive margins for a single `f32` row into `out` (`len == num_outputs()`).
    pub fn predict_row_raw_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
        self.eval_single_row_into(row, true, out, "TreeEnsemble::predict_row_raw_f32_into")
    }

    /// Predicts raw additive margins for a single `f64` row into `out` (`len == num_outputs()`).
    pub fn predict_row_raw_f64_into(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        self.eval_single_row_into(row, true, out, "TreeEnsemble::predict_row_raw_f64_into")
    }

    /// Predicts post-transformed outputs for a single `f32` row into `out` (`len == num_outputs()`).
    pub fn predict_row_f32_into(&self, row: &[f32], out: &mut [f64]) -> Result<()> {
        self.eval_single_row_into(row, false, out, "TreeEnsemble::predict_row_f32_into")
    }

    /// Predicts post-transformed outputs for a single `f64` row into `out` (`len == num_outputs()`).
    pub fn predict_row_f64_into(&self, row: &[f64], out: &mut [f64]) -> Result<()> {
        self.eval_single_row_into(row, false, out, "TreeEnsemble::predict_row_f64_into")
    }

    fn validate_tree_range(&self, tree_range: &Range<usize>) -> Result<()> {
        let total = self.num_trees();
        let tpi = self.trees_per_iteration();
        if tree_range.start > tree_range.end {
            return Err(ArborError::InvalidConfig {
                field: "tree_range",
                reason: format!(
                    "tree_range start ({}) exceeds end ({})",
                    tree_range.start, tree_range.end
                ),
            });
        }
        if tree_range.end > total {
            return Err(ArborError::InvalidConfig {
                field: "tree_range",
                reason: format!(
                    "tree_range end ({}) exceeds num_trees ({total})",
                    tree_range.end
                ),
            });
        }
        if !tree_range.start.is_multiple_of(tpi) {
            return Err(ArborError::InvalidConfig {
                field: "tree_range",
                reason: format!(
                    "tree_range start ({}) must be a multiple of trees_per_iteration ({tpi})",
                    tree_range.start
                ),
            });
        }
        if !tree_range.end.is_multiple_of(tpi) {
            return Err(ArborError::InvalidConfig {
                field: "tree_range",
                reason: format!(
                    "tree_range end ({}) must be a multiple of trees_per_iteration ({tpi})",
                    tree_range.end
                ),
            });
        }
        Ok(())
    }

    fn validate_batch_shapes(
        &self,
        n_rows: usize,
        n_cols: usize,
        out_len: usize,
        context: &'static str,
    ) -> Result<()> {
        if n_cols != self.n_features() {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: self.n_features(),
                actual: n_cols,
            });
        }
        linearspan_core::check_slice_shape(out_len, n_rows, self.num_outputs())
            .map_err(|e| ArborError::matrix(context, e))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_validated_flat_matrix_into<M: MatrixRows>(
        &self,
        trees: &[FlatTree],
        matrix: &M,
        raw_margin: bool,
        out: &mut [f64],
        pool: Option<&ThreadPool>,
        context: &'static str,
    ) -> Result<()> {
        let n_rows = matrix.n_rows();
        let num_outputs = self.num_outputs();
        let base_scores = self.base_scores();
        let post_transform = self.post_transform();
        if trees.is_empty() {
            fill_base_scores_into(base_scores, post_transform, raw_margin, n_rows, out);
            return Ok(());
        }
        let min_grain = infer_flat_min_grain(n_rows, trees);
        let row_tile = matrix.preferred_row_tile(num_outputs);
        let has_deep_trees = trees
            .iter()
            .any(|t| t.max_depth() > ARRAY_TREE_MAX_DEPTH as u32);
        // For deep `d > 6` ensembles on L2-resident feature blocks (`<= 1 MiB`), let each worker
        // sweep each deep tree once across its full row stripe (up to 8192 rows) instead of
        // re-streaming the multi-megabyte ensemble 3x per worker.
        #[cfg(not(miri))]
        let deep_amortize_cap = if has_deep_trees && num_outputs == 1 {
            let row_bytes = matrix
                .feature_cols()
                .saturating_mul(core::mem::size_of::<f32>())
                .max(1);
            ((1_048_576 / row_bytes) & !(INFER_ROW_TILE - 1)).clamp(MAX_CHUNK_AMORTIZE_ROWS, 8192)
        } else {
            MAX_CHUNK_AMORTIZE_ROWS
        };
        #[cfg(miri)]
        let deep_amortize_cap = {
            let _ = has_deep_trees;
            MAX_CHUNK_AMORTIZE_ROWS
        };
        let max_chunk_rows = row_tile.max(deep_amortize_cap);
        let fast_numerical =
            self.is_fast_numerical() || trees.iter().all(FlatTree::is_fast_numerical);
        let is_vector = self.leaf_vector_dim() > 1;
        let simd_mode = PredictSimdMode::detect();
        let simd_lanes = simd_mode.simd_f32_lanes(matrix);

        if fast_numerical {
            if !is_vector && num_outputs == 1 {
                let base_score = base_scores[0];
                let effective_tile = n_rows.min(max_chunk_rows);
                #[cfg(target_arch = "x86_64")]
                if (ARRAY_TREE_MIN_TILE_ROWS..ARRAY_TREE_MAX_MIN_TILE_ROWS)
                    .contains(&effective_tile)
                    && let Some((data, n_cols)) = matrix.row_major_f32()
                {
                    if simd_mode.has_avx512()
                        && n_cols <= predict_avx512::AVX512_MAX_GATHER_COLS
                        && trees.iter().any(|t| {
                            let d = t.max_depth();
                            d > 0
                                && effective_tile
                                    >= flat_tree_min_simd_tile_rows(d, t.num_leaves(), 16)
                        })
                    {
                        parallel_for_each_row_out_with(
                            pool,
                            n_rows,
                            1,
                            min_grain,
                            max_chunk_rows,
                            out,
                            predict_avx512::MicroBatchAvx512Scratch::new,
                            |ms, chunk_start, chunk| {
                                predict_avx512::eval_micro_batch_scalar(
                                    trees,
                                    base_score,
                                    post_transform,
                                    raw_margin,
                                    data,
                                    n_cols,
                                    chunk_start,
                                    chunk,
                                    ms,
                                );
                            },
                        );
                        return Ok(());
                    }
                    if simd_mode.has_avx2()
                        && n_cols <= (i32::MAX as usize) / 8
                        && trees.iter().any(|t| {
                            let d = t.max_depth();
                            d > 0
                                && effective_tile
                                    >= flat_tree_min_simd_tile_rows(d, t.num_leaves(), 8)
                        })
                    {
                        parallel_for_each_row_out_with(
                            pool,
                            n_rows,
                            1,
                            min_grain,
                            max_chunk_rows,
                            out,
                            avx2_array_f32::MicroBatchAvx2Scratch::new,
                            |ms, chunk_start, chunk| {
                                avx2_array_f32::eval_micro_batch_scalar(
                                    trees,
                                    base_score,
                                    post_transform,
                                    raw_margin,
                                    data,
                                    n_cols,
                                    chunk_start,
                                    chunk,
                                    ms,
                                );
                            },
                        );
                        return Ok(());
                    }
                }
                if !any_tree_uses_array_scratch(trees, effective_tile, simd_lanes) {
                    parallel_for_each_row_out_with(
                        pool,
                        n_rows,
                        1,
                        min_grain,
                        row_tile,
                        out,
                        || (),
                        |_, chunk_start, chunk| {
                            eval_tile_scalar_numerical_pointer_only(
                                trees,
                                base_score,
                                post_transform,
                                raw_margin,
                                matrix,
                                chunk_start,
                                chunk,
                                simd_mode,
                            );
                        },
                    );
                    return Ok(());
                }
                parallel_for_each_row_out_with(
                    pool,
                    n_rows,
                    1,
                    min_grain,
                    max_chunk_rows,
                    out,
                    ArrayTreeScratch::new,
                    |scratch, chunk_start, chunk| {
                        let mut tile_off = 0usize;
                        while tile_off < chunk.len() {
                            let tile_len = (chunk.len() - tile_off).min(max_chunk_rows);
                            let tile_out = &mut chunk[tile_off..tile_off + tile_len];
                            eval_tile_scalar_numerical(
                                trees,
                                base_score,
                                post_transform,
                                raw_margin,
                                matrix,
                                chunk_start + tile_off,
                                tile_out,
                                scratch,
                                simd_mode,
                            );
                            tile_off += tile_len;
                        }
                    },
                );
            } else if !is_vector {
                if !any_tree_uses_array_scratch(trees, n_rows.min(max_chunk_rows), simd_lanes) {
                    parallel_for_each_row_out_with(
                        pool,
                        n_rows,
                        num_outputs,
                        min_grain,
                        row_tile,
                        out,
                        || (),
                        |_, chunk_start, chunk| {
                            eval_tile_multi_numerical_pointer_only(
                                trees,
                                base_scores,
                                post_transform,
                                raw_margin,
                                matrix,
                                chunk_start,
                                chunk,
                            );
                        },
                    );
                    return Ok(());
                }
                parallel_for_each_row_out_with(
                    pool,
                    n_rows,
                    num_outputs,
                    min_grain,
                    max_chunk_rows,
                    out,
                    ArrayTreeScratch::new,
                    |scratch, chunk_start, chunk| {
                        let chunk_rows = chunk.len() / num_outputs;
                        let mut tile_off = 0usize;
                        while tile_off < chunk_rows {
                            let tile_len = (chunk_rows - tile_off).min(max_chunk_rows);
                            let tile_out = &mut chunk
                                [tile_off * num_outputs..(tile_off + tile_len) * num_outputs];
                            eval_tile_multi_numerical(
                                trees,
                                base_scores,
                                post_transform,
                                raw_margin,
                                matrix,
                                chunk_start + tile_off,
                                tile_out,
                                scratch,
                                simd_mode,
                            );
                            tile_off += tile_len;
                        }
                    },
                );
            } else {
                if !any_tree_uses_array_scratch(trees, n_rows.min(max_chunk_rows), simd_lanes) {
                    parallel_for_each_row_out_with(
                        pool,
                        n_rows,
                        num_outputs,
                        min_grain,
                        row_tile,
                        out,
                        || (),
                        |_, chunk_start, chunk| {
                            eval_tile_vector_flat_numerical_pointer_only(
                                trees,
                                base_scores,
                                post_transform,
                                raw_margin,
                                matrix,
                                chunk_start,
                                chunk,
                            );
                        },
                    );
                    return Ok(());
                }
                parallel_for_each_row_out_with(
                    pool,
                    n_rows,
                    num_outputs,
                    min_grain,
                    max_chunk_rows,
                    out,
                    ArrayTreeScratch::new,
                    |scratch, chunk_start, chunk| {
                        let chunk_rows = chunk.len() / num_outputs;
                        let mut tile_off = 0usize;
                        while tile_off < chunk_rows {
                            let tile_len = (chunk_rows - tile_off).min(max_chunk_rows);
                            let tile_out = &mut chunk
                                [tile_off * num_outputs..(tile_off + tile_len) * num_outputs];
                            eval_tile_vector_flat_numerical(
                                trees,
                                base_scores,
                                post_transform,
                                raw_margin,
                                matrix,
                                chunk_start + tile_off,
                                tile_out,
                                scratch,
                                simd_mode,
                            );
                            tile_off += tile_len;
                        }
                    },
                );
            }
            return Ok(());
        }

        #[cfg(not(miri))]
        let cat_tile = row_tile.max(256);
        #[cfg(miri)]
        let cat_tile = row_tile;
        let earliest_err_row = AtomicUsize::new(usize::MAX);
        parallel_for_each_row_out_with(
            pool,
            n_rows,
            num_outputs,
            min_grain,
            cat_tile,
            out,
            ArrayTreeScratch::new,
            |scratch, chunk_start, chunk| {
                let chunk_rows = chunk.len() / num_outputs;
                let mut tile_off = 0usize;
                while tile_off < chunk_rows {
                    let global_start = chunk_start + tile_off;
                    if global_start >= earliest_err_row.load(Ordering::Relaxed) {
                        break;
                    }
                    let tile_len = (chunk_rows - tile_off).min(cat_tile);
                    let tile_out =
                        &mut chunk[tile_off * num_outputs..(tile_off + tile_len) * num_outputs];
                    if is_vector {
                        eval_tile_vector_flat_categorical(
                            trees,
                            base_scores,
                            post_transform,
                            raw_margin,
                            matrix,
                            global_start,
                            global_start,
                            tile_out,
                            &earliest_err_row,
                            scratch,
                            simd_mode,
                        );
                    } else {
                        eval_tile_categorical(
                            trees,
                            base_scores,
                            post_transform,
                            raw_margin,
                            matrix,
                            global_start,
                            global_start,
                            tile_out,
                            &earliest_err_row,
                            scratch,
                            simd_mode,
                        );
                    }
                    tile_off += tile_len;
                }
            },
        );

        let failed_row = earliest_err_row.load(Ordering::Relaxed);
        if failed_row != usize::MAX {
            let row = matrix.row(failed_row);
            for tree in trees {
                if let Err((feat, val)) = eval_tree_general_leaf(tree, row) {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "categorical feature {feat} at row {failed_row} requires an integer value, got {val}"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_validated_oblivious_matrix_into<M: MatrixRows>(
        &self,
        trees: &[ObliviousTree],
        matrix: &M,
        raw_margin: bool,
        out: &mut [f64],
        pool: Option<&ThreadPool>,
        context: &'static str,
    ) -> Result<()> {
        let n_rows = matrix.n_rows();
        let num_outputs = self.num_outputs();
        let base_scores = self.base_scores();
        let post_transform = self.post_transform();
        if trees.is_empty() {
            fill_base_scores_into(base_scores, post_transform, raw_margin, n_rows, out);
            return Ok(());
        }
        let leaf_vector_dim = self.leaf_vector_dim();
        let min_grain = infer_min_grain(n_rows, trees.len());
        let row_tile = matrix.preferred_row_tile(num_outputs);
        let max_chunk_rows = row_tile.max(MAX_CHUNK_AMORTIZE_ROWS);
        let fast_numerical =
            self.is_fast_numerical() || trees.iter().all(ObliviousTree::is_fast_numerical);
        let simd_mode = PredictSimdMode::detect();

        if fast_numerical {
            parallel_for_each_row_out_with(
                pool,
                n_rows,
                num_outputs,
                min_grain,
                max_chunk_rows,
                out,
                || (),
                |_, chunk_start, chunk| {
                    let chunk_rows = chunk.len() / num_outputs;
                    let mut tile_off = 0usize;
                    while tile_off < chunk_rows {
                        let tile_len = (chunk_rows - tile_off).min(max_chunk_rows);
                        let tile_out =
                            &mut chunk[tile_off * num_outputs..(tile_off + tile_len) * num_outputs];
                        eval_tile_oblivious_numerical(
                            trees,
                            leaf_vector_dim,
                            base_scores,
                            post_transform,
                            raw_margin,
                            matrix,
                            chunk_start + tile_off,
                            tile_out,
                            simd_mode,
                        );
                        tile_off += tile_len;
                    }
                },
            );
            return Ok(());
        }

        #[cfg(not(miri))]
        let cat_tile = row_tile.max(256);
        #[cfg(miri)]
        let cat_tile = row_tile;
        let earliest_err_row = AtomicUsize::new(usize::MAX);
        parallel_for_each_row_out_with(
            pool,
            n_rows,
            num_outputs,
            min_grain,
            cat_tile,
            out,
            || (),
            |_, chunk_start, chunk| {
                let chunk_rows = chunk.len() / num_outputs;
                let mut tile_off = 0usize;
                while tile_off < chunk_rows {
                    let global_start = chunk_start + tile_off;
                    if global_start >= earliest_err_row.load(Ordering::Relaxed) {
                        break;
                    }
                    let tile_len = (chunk_rows - tile_off).min(cat_tile);
                    let tile_out =
                        &mut chunk[tile_off * num_outputs..(tile_off + tile_len) * num_outputs];
                    eval_tile_oblivious_categorical(
                        trees,
                        leaf_vector_dim,
                        base_scores,
                        post_transform,
                        raw_margin,
                        matrix,
                        global_start,
                        global_start,
                        tile_out,
                        &earliest_err_row,
                        simd_mode,
                    );
                    tile_off += tile_len;
                }
            },
        );

        let failed_row = earliest_err_row.load(Ordering::Relaxed);
        if failed_row != usize::MAX {
            let row = matrix.row(failed_row);
            for tree in trees {
                if let Err((feat, val)) = eval_oblivious_general_leaf(tree, row) {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "categorical feature {feat} at row {failed_row} requires an integer value, got {val}"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_validated_matrix_range_into<M: MatrixRows>(
        &self,
        matrix: &M,
        tree_range: Range<usize>,
        raw_margin: bool,
        out: &mut [f64],
        pool: Option<&ThreadPool>,
        context: &'static str,
    ) -> Result<()> {
        if tree_range.is_empty() {
            fill_base_scores_into(
                self.base_scores(),
                self.post_transform(),
                raw_margin,
                matrix.n_rows(),
                out,
            );
            return Ok(());
        }
        match self.tree_storage() {
            EnsembleTrees::Flat(all) => self.eval_validated_flat_matrix_into(
                &all[tree_range],
                matrix,
                raw_margin,
                out,
                pool,
                context,
            ),
            EnsembleTrees::Oblivious(all) => self.eval_validated_oblivious_matrix_into(
                &all[tree_range],
                matrix,
                raw_margin,
                out,
                pool,
                context,
            ),
        }
    }

    #[cfg(test)]
    fn eval_validated_matrix_into<M: MatrixRows>(
        &self,
        matrix: &M,
        raw_margin: bool,
        out: &mut [f64],
        pool: Option<&ThreadPool>,
        context: &'static str,
    ) -> Result<()> {
        self.eval_validated_matrix_range_into(
            matrix,
            0..self.num_trees(),
            raw_margin,
            out,
            pool,
            context,
        )
    }

    #[inline]
    fn copy_col_major_rows_native<T: PredictFloat>(
        view: ColMajorView<'_, T>,
        start: usize,
        count: usize,
        stride: usize,
        out: &mut [T],
        context: &'static str,
    ) -> Result<()> {
        let src = view
            .matrix()
            .subrows(start, count)
            .map_err(|e| ArborError::matrix(context, e))?;
        let dst =
            linearspan_core::MatMut::from_strided_slice_mut(out, count, view.n_cols(), stride, 1)
                .map_err(|e| ArborError::matrix(context, e))?;
        linearspan_blas::transpose_tile_col_to_row(src, dst)
            .map_err(|e| ArborError::matrix(context, e))
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_validated_flat_col_major_transposed_buf_into<T: PredictFloat, const BUF_LEN: usize>(
        &self,
        trees: &[FlatTree],
        view: ColMajorView<'_, T>,
        raw_margin: bool,
        out: &mut [f64],
        pool: Option<&ThreadPool>,
        context: &'static str,
    ) -> Result<()> {
        let n_rows = view.n_rows();
        let n_cols = view.n_cols();
        let num_outputs = self.num_outputs();
        let base_scores = self.base_scores();
        let post_transform = self.post_transform();
        let min_grain = infer_flat_min_grain(n_rows, trees);

        let row_stride = linearspan_blas::l1d_tile_row_stride(n_cols);
        let max_rows_in_buf = (BUF_LEN / row_stride).clamp(1, COL_MAJOR_TILE_MAX_ROWS);
        let tile_rows_cap = if max_rows_in_buf >= 8 {
            max_rows_in_buf & !7
        } else {
            max_rows_in_buf
        };

        let fast_numerical =
            self.is_fast_numerical() || trees.iter().all(FlatTree::is_fast_numerical);
        let general = !fast_numerical;
        let is_vector = self.leaf_vector_dim() > 1;
        let simd_mode = PredictSimdMode::detect();
        let earliest_err_row = AtomicUsize::new(usize::MAX);
        let tile_error = OnceLock::new();
        let max_chunk = tile_rows_cap.saturating_mul(4).max(tile_rows_cap);
        parallel_for_each_row_out_with(
            pool,
            n_rows,
            num_outputs,
            min_grain,
            max_chunk,
            out,
            || ([T::ZERO; BUF_LEN], ArrayTreeScratch::new()),
            |(tile_rm, scratch), chunk_start, chunk| {
                let chunk_rows = chunk.len() / num_outputs;
                for tile_off in (0..chunk_rows).step_by(tile_rows_cap) {
                    let global_start = chunk_start + tile_off;
                    if general && global_start >= earliest_err_row.load(Ordering::Relaxed) {
                        break;
                    }
                    let tile_len = (chunk_rows - tile_off).min(tile_rows_cap);
                    let tile_slice = &mut tile_rm[..tile_len * row_stride];
                    if !trees.is_empty()
                        && let Err(error) = Self::copy_col_major_rows_native(
                            view,
                            global_start,
                            tile_len,
                            row_stride,
                            tile_slice,
                            context,
                        )
                    {
                        tile_error.get_or_init(|| error);
                        break;
                    }
                    let tile_src = RowMajorSource {
                        data: tile_slice,
                        n_rows: tile_len,
                        n_cols: row_stride,
                    };
                    let tile_out =
                        &mut chunk[tile_off * num_outputs..(tile_off + tile_len) * num_outputs];
                    if general {
                        if is_vector {
                            eval_tile_vector_flat_categorical(
                                trees,
                                base_scores,
                                post_transform,
                                raw_margin,
                                &tile_src,
                                0,
                                global_start,
                                tile_out,
                                &earliest_err_row,
                                scratch,
                                simd_mode,
                            );
                        } else {
                            eval_tile_categorical(
                                trees,
                                base_scores,
                                post_transform,
                                raw_margin,
                                &tile_src,
                                0,
                                global_start,
                                tile_out,
                                &earliest_err_row,
                                scratch,
                                simd_mode,
                            );
                        }
                    } else if !is_vector && num_outputs == 1 {
                        eval_tile_scalar_numerical(
                            trees,
                            base_scores[0],
                            post_transform,
                            raw_margin,
                            &tile_src,
                            0,
                            tile_out,
                            scratch,
                            simd_mode,
                        );
                    } else if !is_vector {
                        eval_tile_multi_numerical(
                            trees,
                            base_scores,
                            post_transform,
                            raw_margin,
                            &tile_src,
                            0,
                            tile_out,
                            scratch,
                            simd_mode,
                        );
                    } else {
                        eval_tile_vector_flat_numerical(
                            trees,
                            base_scores,
                            post_transform,
                            raw_margin,
                            &tile_src,
                            0,
                            tile_out,
                            scratch,
                            simd_mode,
                        );
                    }
                }
            },
        );
        if let Some(error) = tile_error.into_inner() {
            return Err(error);
        }

        let failed_row = earliest_err_row.load(Ordering::Relaxed);
        if failed_row != usize::MAX {
            let row = ColMajorStridedRow {
                view,
                row: failed_row,
            };
            for tree in trees {
                if let Err((feat, val)) = eval_tree_general_leaf(tree, row) {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "categorical feature {feat} at row {failed_row} requires an integer value, got {val}"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    /// Zero-allocation stack-transposed batch evaluation for validated [`ColMajorView`] matrices
    /// with `n_cols <= COL_MAJOR_TILE_MAX_COLS` on [`FlatTree`] ensembles (scalar & vector-leaf).
    #[allow(clippy::too_many_arguments)]
    fn eval_validated_flat_col_major_transposed_into<T: PredictFloat>(
        &self,
        trees: &[FlatTree],
        view: ColMajorView<'_, T>,
        raw_margin: bool,
        out: &mut [f64],
        pool: Option<&ThreadPool>,
        context: &'static str,
    ) -> Result<()> {
        let n_rows = view.n_rows();
        if trees.is_empty() {
            fill_base_scores_into(
                self.base_scores(),
                self.post_transform(),
                raw_margin,
                n_rows,
                out,
            );
            return Ok(());
        }
        let fast_numerical =
            self.is_fast_numerical() || trees.iter().all(FlatTree::is_fast_numerical);
        let is_vector = self.leaf_vector_dim() > 1;
        let simd_mode = PredictSimdMode::detect();
        let row_stride_probe = linearspan_blas::l1d_tile_row_stride(view.n_cols());
        let simd_lanes =
            simd_mode.simd_f32_lanes_for_cols(T::as_f32_slice(&[]).is_some(), row_stride_probe);
        if fast_numerical
            && n_rows <= COL_MAJOR_MICRO_ROWS
            && !any_tree_uses_array_scratch(trees, n_rows, simd_lanes)
        {
            let num_outputs = self.num_outputs();
            let base_scores = self.base_scores();
            let post_transform = self.post_transform();
            let min_grain = infer_min_grain(n_rows, trees.len());
            let row_stride = row_stride_probe;
            let tile_error = OnceLock::new();
            parallel_for_each_row_out_with(
                pool,
                n_rows,
                num_outputs,
                min_grain,
                COL_MAJOR_MICRO_ROWS,
                out,
                || [T::ZERO; COL_MAJOR_MICRO_BUF_LEN],
                |tile_rm, chunk_start, chunk| {
                    let chunk_rows = chunk.len() / num_outputs;
                    let tile_slice = &mut tile_rm[..chunk_rows * row_stride];
                    if let Err(error) = Self::copy_col_major_rows_native(
                        view,
                        chunk_start,
                        chunk_rows,
                        row_stride,
                        tile_slice,
                        context,
                    ) {
                        tile_error.get_or_init(|| error);
                        return;
                    }
                    let tile_src = RowMajorSource {
                        data: tile_slice,
                        n_rows: chunk_rows,
                        n_cols: row_stride,
                    };
                    if !is_vector && num_outputs == 1 {
                        eval_tile_scalar_numerical_pointer_only(
                            trees,
                            base_scores[0],
                            post_transform,
                            raw_margin,
                            &tile_src,
                            0,
                            chunk,
                            simd_mode,
                        );
                    } else if !is_vector {
                        eval_tile_multi_numerical_pointer_only(
                            trees,
                            base_scores,
                            post_transform,
                            raw_margin,
                            &tile_src,
                            0,
                            chunk,
                        );
                    } else {
                        eval_tile_vector_flat_numerical_pointer_only(
                            trees,
                            base_scores,
                            post_transform,
                            raw_margin,
                            &tile_src,
                            0,
                            chunk,
                        );
                    }
                },
            );
            if let Some(error) = tile_error.into_inner() {
                return Err(error);
            }
            return Ok(());
        }
        if n_rows <= COL_MAJOR_TILE_ROWS {
            self.eval_validated_flat_col_major_transposed_buf_into::<T, COL_MAJOR_TILE_BUF_LEN>(
                trees, view, raw_margin, out, pool, context,
            )
        } else {
            self.eval_validated_flat_col_major_transposed_buf_into::<T, COL_MAJOR_STRIPE_BUF_LEN>(
                trees, view, raw_margin, out, pool, context,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_row_major_range_generic_into<T: PredictFloat>(
        &self,
        view: RowMajorView<'_, T>,
        tree_range: Range<usize>,
        raw_margin: bool,
        out: &mut [f64],
        pool: Option<&ThreadPool>,
        context: &'static str,
    ) -> Result<()> {
        self.validate_batch_shapes(view.n_rows(), view.n_cols(), out.len(), context)?;
        let val_pool = pool.filter(|_| {
            view.n_rows().saturating_mul(view.n_cols()) >= PREDICT_PARALLEL_VALIDATE_CELLS
        });
        validate_row_major_no_inf(view, val_pool, context)?;
        let src = RowMajorSource {
            data: view.data(),
            n_rows: view.n_rows(),
            n_cols: view.n_cols(),
        };
        self.eval_validated_matrix_range_into(&src, tree_range, raw_margin, out, pool, context)
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_col_major_range_generic_into<T: PredictFloat>(
        &self,
        view: ColMajorView<'_, T>,
        tree_range: Range<usize>,
        raw_margin: bool,
        out: &mut [f64],
        pool: Option<&ThreadPool>,
        context: &'static str,
    ) -> Result<()> {
        self.validate_batch_shapes(view.n_rows(), view.n_cols(), out.len(), context)?;
        let val_pool = pool.filter(|_| {
            view.n_rows().saturating_mul(view.n_cols()) >= PREDICT_PARALLEL_VALIDATE_CELLS
        });
        validate_col_major_no_inf(view, val_pool, context)?;
        if tree_range.is_empty() {
            fill_base_scores_into(
                self.base_scores(),
                self.post_transform(),
                raw_margin,
                view.n_rows(),
                out,
            );
            return Ok(());
        }
        if let EnsembleTrees::Flat(all) = self.tree_storage()
            && view.n_cols() <= COL_MAJOR_TILE_MAX_COLS
        {
            return self.eval_validated_flat_col_major_transposed_into(
                &all[tree_range],
                view,
                raw_margin,
                out,
                pool,
                context,
            );
        }
        if let Some(data) = view.contiguous_data() {
            let src = ColMajorContigSource {
                data,
                n_rows: view.n_rows(),
                n_cols: view.n_cols(),
            };
            self.eval_validated_matrix_range_into(&src, tree_range, raw_margin, out, pool, context)
        } else {
            let src = ColMajorStridedSource { view };
            self.eval_validated_matrix_range_into(&src, tree_range, raw_margin, out, pool, context)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_csr_range_generic_into<T: FloatElement>(
        &self,
        view: CsrView<'_, T>,
        tree_range: Range<usize>,
        raw_margin: bool,
        out: &mut [f64],
        pool: Option<&ThreadPool>,
        context: &'static str,
    ) -> Result<()> {
        self.validate_batch_shapes(view.n_rows(), view.n_cols(), out.len(), context)?;
        let val_pool = pool.filter(|_| view.values().len() >= PREDICT_PARALLEL_VALIDATE_CELLS);
        validate_csr_no_inf(view, val_pool, context)?;
        let src = CsrSource {
            n_rows: view.n_rows(),
            n_cols: view.n_cols(),
            base: view.base_offset(),
            indptr: view.indptr(),
            indices: view.indices(),
            values: view.values(),
        };
        self.eval_validated_matrix_range_into(&src, tree_range, raw_margin, out, pool, context)
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_block_range_generic_into(
        &self,
        view: RowBlockView<'_>,
        tree_range: Range<usize>,
        raw_margin: bool,
        out: &mut [f64],
        pool: Option<&ThreadPool>,
        context: &'static str,
    ) -> Result<()> {
        match view {
            RowBlockView::RowMajorF32(v) => self.predict_row_major_range_generic_into(
                v, tree_range, raw_margin, out, pool, context,
            ),
            RowBlockView::RowMajorF64(v) => self.predict_row_major_range_generic_into(
                v, tree_range, raw_margin, out, pool, context,
            ),
            RowBlockView::ColMajorF32(v) => self.predict_col_major_range_generic_into(
                v, tree_range, raw_margin, out, pool, context,
            ),
            RowBlockView::ColMajorF64(v) => self.predict_col_major_range_generic_into(
                v, tree_range, raw_margin, out, pool, context,
            ),
            RowBlockView::CsrF32(v) => {
                self.predict_csr_range_generic_into(v, tree_range, raw_margin, out, pool, context)
            }
            RowBlockView::CsrF64(v) => {
                self.predict_csr_range_generic_into(v, tree_range, raw_margin, out, pool, context)
            }
        }
    }

    fn eval_validated_leaf_matrix_into<M: MatrixRows>(
        &self,
        matrix: &M,
        out_leaves: &mut [u32],
        pool: Option<&ThreadPool>,
        context: &'static str,
    ) -> Result<()> {
        let n_rows = matrix.n_rows();
        let num_trees = self.num_trees();
        if n_rows == 0 || num_trees == 0 {
            return Ok(());
        }
        let min_grain = infer_min_grain(n_rows, num_trees);
        let row_tile = matrix.preferred_row_tile(1);
        // Bound per-worker output chunk to L2 (~256 KiB of u32 leaf IDs), rounded to a multiple of
        // `INFER_ROW_TILE` (64 rows -> 64 * num_trees * 4 = multiple of 256 bytes = 4 cache lines)
        // to avoid both L2 spill on wide ensembles and false sharing across adjacent chunks.
        let min_l2 = (INFER_ROW_TILE * 4).min(MAX_CHUNK_AMORTIZE_ROWS);
        let l2_rows = ((256 * 1024) / (num_trees.saturating_mul(4)).max(1))
            .clamp(min_l2, MAX_CHUNK_AMORTIZE_ROWS)
            & !(INFER_ROW_TILE - 1);
        let max_chunk_rows = row_tile.max(l2_rows).max(INFER_ROW_TILE);
        let all_fast_numerical = self.is_fast_numerical()
            || match self.tree_storage() {
                EnsembleTrees::Flat(trees) => trees.iter().all(FlatTree::is_fast_numerical),
                EnsembleTrees::Oblivious(trees) => {
                    trees.iter().all(ObliviousTree::is_fast_numerical)
                }
            };
        let earliest_err_row = AtomicUsize::new(usize::MAX);
        let simd_mode = PredictSimdMode::detect();

        let stripe_rows = l2_rows.max(INFER_ROW_TILE);
        match self.tree_storage() {
            EnsembleTrees::Flat(trees) => {
                #[cfg(target_arch = "x86_64")]
                let simd_lanes = if all_fast_numerical {
                    simd_mode.simd_f32_lanes(matrix)
                } else {
                    0
                };
                #[cfg(target_arch = "x86_64")]
                let has_d_le6 = simd_lanes > 0
                    && trees.iter().any(|t| {
                        let d = t.max_depth();
                        d >= 1 && d <= ARRAY_TREE_MAX_DEPTH as u32
                    });
                #[cfg(target_arch = "x86_64")]
                let has_d_gt6 = simd_lanes > 0
                    && trees
                        .iter()
                        .any(|t| t.max_depth() > ARRAY_TREE_MAX_DEPTH as u32);

                #[cfg(target_arch = "x86_64")]
                if has_d_le6 {
                    parallel_for_each_row_slice_with(
                        pool,
                        n_rows,
                        num_trees,
                        min_grain,
                        max_chunk_rows,
                        out_leaves,
                        LeafMatrixBatchScratch::new,
                        |scratch, chunk_start, chunk| {
                            let chunk_rows = chunk.len() / num_trees;
                            let mut r_off = 0usize;
                            while r_off < chunk_rows {
                                let take = (chunk_rows - r_off).min(stripe_rows);
                                eval_leaf_matrix_flat_chunk(
                                    trees,
                                    all_fast_numerical,
                                    matrix,
                                    chunk_start + r_off,
                                    &mut chunk[r_off * num_trees..(r_off + take) * num_trees],
                                    &earliest_err_row,
                                    simd_mode,
                                    Some(scratch),
                                    None,
                                );
                                r_off += take;
                            }
                        },
                    );
                } else if has_d_gt6 {
                    parallel_for_each_row_slice_with(
                        pool,
                        n_rows,
                        num_trees,
                        min_grain,
                        max_chunk_rows,
                        out_leaves,
                        LeafMatrixHybridScratch::new,
                        |scratch, chunk_start, chunk| {
                            let chunk_rows = chunk.len() / num_trees;
                            let mut r_off = 0usize;
                            while r_off < chunk_rows {
                                let take = (chunk_rows - r_off).min(stripe_rows);
                                eval_leaf_matrix_flat_chunk(
                                    trees,
                                    all_fast_numerical,
                                    matrix,
                                    chunk_start + r_off,
                                    &mut chunk[r_off * num_trees..(r_off + take) * num_trees],
                                    &earliest_err_row,
                                    simd_mode,
                                    None,
                                    Some(scratch),
                                );
                                r_off += take;
                            }
                        },
                    );
                } else {
                    parallel_for_each_row_slice_with(
                        pool,
                        n_rows,
                        num_trees,
                        min_grain,
                        max_chunk_rows,
                        out_leaves,
                        || (),
                        |_, chunk_start, chunk| {
                            eval_leaf_matrix_flat_chunk(
                                trees,
                                all_fast_numerical,
                                matrix,
                                chunk_start,
                                chunk,
                                &earliest_err_row,
                                simd_mode,
                                None,
                                None,
                            );
                        },
                    );
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let _ = stripe_rows;
                    parallel_for_each_row_slice_with(
                        pool,
                        n_rows,
                        num_trees,
                        min_grain,
                        max_chunk_rows,
                        out_leaves,
                        || (),
                        |_, chunk_start, chunk| {
                            eval_leaf_matrix_flat_chunk(
                                trees,
                                all_fast_numerical,
                                matrix,
                                chunk_start,
                                chunk,
                                &earliest_err_row,
                                simd_mode,
                            );
                        },
                    );
                }
                let failed_row = earliest_err_row.load(Ordering::Relaxed);
                if failed_row != usize::MAX {
                    let row = matrix.row(failed_row);
                    for tree in trees {
                        if let Err((feat, val)) = eval_tree_general_leaf(tree, row) {
                            return Err(ArborError::InvalidData {
                                context,
                                reason: format!(
                                    "categorical feature {feat} at row {failed_row} requires an integer value, got {val}"
                                ),
                            });
                        }
                    }
                }
            }
            EnsembleTrees::Oblivious(trees) => {
                parallel_for_each_row_slice_with(
                    pool,
                    n_rows,
                    num_trees,
                    min_grain,
                    max_chunk_rows,
                    out_leaves,
                    || (),
                    |_, chunk_start, chunk| {
                        eval_leaf_matrix_oblivious_chunk(
                            trees,
                            all_fast_numerical,
                            matrix,
                            chunk_start,
                            chunk,
                            &earliest_err_row,
                            simd_mode,
                        );
                    },
                );
                let failed_row = earliest_err_row.load(Ordering::Relaxed);
                if failed_row != usize::MAX {
                    let row = matrix.row(failed_row);
                    for tree in trees {
                        if let Err((feat, val)) = eval_oblivious_general_leaf(tree, row) {
                            return Err(ArborError::InvalidData {
                                context,
                                reason: format!(
                                    "categorical feature {feat} at row {failed_row} requires an integer value, got {val}"
                                ),
                            });
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn predict_leaf_matrix_generic_into(
        &self,
        view: RowBlockView<'_>,
        out_leaves: &mut [u32],
        pool: Option<&ThreadPool>,
        context: &'static str,
    ) -> Result<()> {
        if view.n_cols() != self.n_features() {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: self.n_features(),
                actual: view.n_cols(),
            });
        }
        linearspan_core::check_slice_shape(out_leaves.len(), view.n_rows(), self.num_trees())
            .map_err(|e| ArborError::matrix(context, e))?;
        validate_row_block_no_inf(view, pool, context)?;
        if view.n_rows() == 0 || self.num_trees() == 0 {
            return Ok(());
        }
        match view {
            RowBlockView::RowMajorF32(v) => {
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.eval_validated_leaf_matrix_into(&src, out_leaves, pool, context)
            }
            RowBlockView::RowMajorF64(v) => {
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.eval_validated_leaf_matrix_into(&src, out_leaves, pool, context)
            }
            RowBlockView::ColMajorF32(v) => {
                if let Some(data) = v.contiguous_data() {
                    let src = ColMajorContigSource {
                        data,
                        n_rows: v.n_rows(),
                        n_cols: v.n_cols(),
                    };
                    self.eval_validated_leaf_matrix_into(&src, out_leaves, pool, context)
                } else {
                    let src = ColMajorStridedSource { view: v };
                    self.eval_validated_leaf_matrix_into(&src, out_leaves, pool, context)
                }
            }
            RowBlockView::ColMajorF64(v) => {
                if let Some(data) = v.contiguous_data() {
                    let src = ColMajorContigSource {
                        data,
                        n_rows: v.n_rows(),
                        n_cols: v.n_cols(),
                    };
                    self.eval_validated_leaf_matrix_into(&src, out_leaves, pool, context)
                } else {
                    let src = ColMajorStridedSource { view: v };
                    self.eval_validated_leaf_matrix_into(&src, out_leaves, pool, context)
                }
            }
            RowBlockView::CsrF32(v) => {
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.eval_validated_leaf_matrix_into(&src, out_leaves, pool, context)
            }
            RowBlockView::CsrF64(v) => {
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.eval_validated_leaf_matrix_into(&src, out_leaves, pool, context)
            }
        }
    }

    /// Predicts a row-major `f32` batch on the calling thread without a pool
    /// or heap allocation. Set `raw_margin` to skip the output transform.
    pub fn predict_row_major_f32_seq_into(
        &self,
        view: RowMajorView<'_, f32>,
        raw_margin: bool,
        out: &mut [f64],
    ) -> Result<()> {
        self.predict_row_major_range_generic_into(
            view,
            0..self.num_trees(),
            raw_margin,
            out,
            None,
            "TreeEnsemble::predict_row_major_f32_seq_into",
        )
    }

    /// Zero-allocation, cache-tiled parallel batch inference over a [`RowMajorView`] of `f32`.
    ///
    /// Writes `view.n_rows() * self.num_outputs()` predictions in row-major order into `out`.
    /// On `±inf`, returns [`ArborError::InvalidFloat`] with `index = row * n_cols + col` for the
    /// lexicographically earliest `(row, col)` across all thread counts.
    pub fn predict_row_major_f32_into(
        &self,
        view: RowMajorView<'_, f32>,
        raw_margin: bool,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.predict_row_major_range_generic_into(
            view,
            0..self.num_trees(),
            raw_margin,
            out,
            Some(pool),
            "TreeEnsemble::predict_row_major_f32_into",
        )
    }

    /// Predicts a row-major `f64` batch on the calling thread without a pool
    /// or heap allocation. Set `raw_margin` to skip the output transform.
    pub fn predict_row_major_f64_seq_into(
        &self,
        view: RowMajorView<'_, f64>,
        raw_margin: bool,
        out: &mut [f64],
    ) -> Result<()> {
        self.predict_row_major_range_generic_into(
            view,
            0..self.num_trees(),
            raw_margin,
            out,
            None,
            "TreeEnsemble::predict_row_major_f64_seq_into",
        )
    }

    /// Zero-allocation, cache-tiled parallel batch inference over a [`RowMajorView`] of `f64`.
    ///
    /// Writes `view.n_rows() * self.num_outputs()` predictions in row-major order into `out`.
    /// On `±inf`, returns [`ArborError::InvalidFloat`] with `index = row * n_cols + col` for the
    /// lexicographically earliest `(row, col)` across all thread counts.
    pub fn predict_row_major_f64_into(
        &self,
        view: RowMajorView<'_, f64>,
        raw_margin: bool,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.predict_row_major_range_generic_into(
            view,
            0..self.num_trees(),
            raw_margin,
            out,
            Some(pool),
            "TreeEnsemble::predict_row_major_f64_into",
        )
    }

    /// Predicts a column-major `f32` batch (contiguous or strided) on the calling thread without
    /// a [`ThreadPool`] or heap allocations. Set `raw_margin` to skip the output transform.
    pub fn predict_col_major_f32_seq_into(
        &self,
        view: ColMajorView<'_, f32>,
        raw_margin: bool,
        out: &mut [f64],
    ) -> Result<()> {
        self.predict_col_major_range_generic_into(
            view,
            0..self.num_trees(),
            raw_margin,
            out,
            None,
            "TreeEnsemble::predict_col_major_f32_seq_into",
        )
    }

    /// Predicts a column-major `f64` batch (contiguous or strided) on the calling thread without
    /// a [`ThreadPool`] or heap allocations. Set `raw_margin` to skip the output transform.
    pub fn predict_col_major_f64_seq_into(
        &self,
        view: ColMajorView<'_, f64>,
        raw_margin: bool,
        out: &mut [f64],
    ) -> Result<()> {
        self.predict_col_major_range_generic_into(
            view,
            0..self.num_trees(),
            raw_margin,
            out,
            None,
            "TreeEnsemble::predict_col_major_f64_seq_into",
        )
    }

    /// Predicts a CSR sparse `f32` batch on the calling thread without a [`ThreadPool`] or heap
    /// allocations. Set `raw_margin` to skip the output transform.
    pub fn predict_csr_f32_seq_into(
        &self,
        view: CsrView<'_, f32>,
        raw_margin: bool,
        out: &mut [f64],
    ) -> Result<()> {
        self.predict_csr_range_generic_into(
            view,
            0..self.num_trees(),
            raw_margin,
            out,
            None,
            "TreeEnsemble::predict_csr_f32_seq_into",
        )
    }

    /// Predicts a CSR sparse `f64` batch on the calling thread without a [`ThreadPool`] or heap
    /// allocations. Set `raw_margin` to skip the output transform.
    pub fn predict_csr_f64_seq_into(
        &self,
        view: CsrView<'_, f64>,
        raw_margin: bool,
        out: &mut [f64],
    ) -> Result<()> {
        self.predict_csr_range_generic_into(
            view,
            0..self.num_trees(),
            raw_margin,
            out,
            None,
            "TreeEnsemble::predict_csr_f64_seq_into",
        )
    }

    /// Pool-free sequential batch inference over any [`RowBlockView`] (`RowMajor`, contiguous or
    /// strided `ColMajor`, or `Csr`; `f32` or `f64`) directly on the calling thread with zero
    /// heap allocations and bit-exact (`0`-ULP) parity against [`Self::predict_block_into`] on a
    /// 1-thread [`ThreadPool`].
    pub fn predict_block_seq_into(
        &self,
        view: RowBlockView<'_>,
        raw_margin: bool,
        out: &mut [f64],
    ) -> Result<()> {
        self.predict_block_range_generic_into(
            view,
            0..self.num_trees(),
            raw_margin,
            out,
            None,
            "TreeEnsemble::predict_block_seq_into",
        )
    }

    /// Zero-allocation, cache-tiled parallel batch inference over any [`RowBlockView`]
    /// (`RowMajor`, `ColMajor`, or `Csr`; `f32` or `f64`).
    ///
    /// Writes `view.n_rows() * self.num_outputs()` predictions in row-major order into `out`
    /// with bit-for-bit (`0` ULP) parity against single-row inference across all layouts and
    /// thread counts.
    pub fn predict_block_into(
        &self,
        view: RowBlockView<'_>,
        raw_margin: bool,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.predict_block_range_generic_into(
            view,
            0..self.num_trees(),
            raw_margin,
            out,
            Some(pool),
            "TreeEnsemble::predict_block_into",
        )
    }

    /// Non-mutating pool-free sequential batch inference evaluating only `tree_range` of trees
    /// (starting from `base_scores()` and applying `post_transform()` when `!raw_margin`).
    ///
    /// Validates `tree_range.start <= tree_range.end <= self.num_trees()` and alignment with
    /// `self.trees_per_iteration()`, handles empty ranges cleanly by emitting post-transformed
    /// (or raw) `base_scores()`, and matches `truncate_trees(k)` + `predict_block_seq_into` to
    /// `0` ULP for `0..k`.
    pub fn predict_block_with_range_seq_into(
        &self,
        view: RowBlockView<'_>,
        tree_range: Range<usize>,
        raw_margin: bool,
        out: &mut [f64],
    ) -> Result<()> {
        self.validate_tree_range(&tree_range)?;
        self.predict_block_range_generic_into(
            view,
            tree_range,
            raw_margin,
            out,
            None,
            "TreeEnsemble::predict_block_with_range_seq_into",
        )
    }

    /// Non-mutating zero-allocation parallel batch inference evaluating only `tree_range` of
    /// trees, bit-for-bit (`0` ULP) identical to [`Self::predict_block_with_range_seq_into`]
    /// across all thread counts and `RowBlockView` layouts.
    pub fn predict_block_with_range_into(
        &self,
        view: RowBlockView<'_>,
        tree_range: Range<usize>,
        raw_margin: bool,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.validate_tree_range(&tree_range)?;
        self.predict_block_range_generic_into(
            view,
            tree_range,
            raw_margin,
            out,
            Some(pool),
            "TreeEnsemble::predict_block_with_range_into",
        )
    }

    /// Pool-free sequential batch leaf-index routing over any [`RowBlockView`], writing a
    /// row-major `view.n_rows() * self.num_trees()` matrix of `u32` leaf IDs into `out_leaves`.
    ///
    /// Supports both [`FlatTree`] (`node.leaf_id()`) and [`ObliviousTree`] (MSB-first leaf index),
    /// scalar and vector-leaf ensembles, with zero heap allocations and fail-closed shape /
    /// non-finite / categorical validation.
    pub fn predict_leaf_matrix_seq_into(
        &self,
        view: RowBlockView<'_>,
        out_leaves: &mut [u32],
    ) -> Result<()> {
        self.predict_leaf_matrix_generic_into(
            view,
            out_leaves,
            None,
            "TreeEnsemble::predict_leaf_matrix_seq_into",
        )
    }

    /// Zero-allocation parallel batch leaf-index routing over any [`RowBlockView`], writing a
    /// row-major `view.n_rows() * self.num_trees()` matrix of `u32` leaf IDs into `out_leaves`,
    /// bit-for-bit identical to [`Self::predict_leaf_matrix_seq_into`] across all thread counts.
    pub fn predict_leaf_matrix_into(
        &self,
        view: RowBlockView<'_>,
        out_leaves: &mut [u32],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.predict_leaf_matrix_generic_into(
            view,
            out_leaves,
            Some(pool),
            "TreeEnsemble::predict_leaf_matrix_into",
        )
    }

    /// Convenience allocating wrapper around [`Self::predict_block_into`].
    pub fn predict_block(
        &self,
        view: RowBlockView<'_>,
        raw_margin: bool,
        pool: &ThreadPool,
    ) -> Result<Vec<f64>> {
        const CTX: &str = "TreeEnsemble::predict_block";
        if view.n_cols() != self.n_features() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features(),
                actual: view.n_cols(),
            });
        }
        let expected_out = view
            .n_rows()
            .checked_mul(self.num_outputs())
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "n_rows ({}) * num_outputs ({}) overflows usize",
                    view.n_rows(),
                    self.num_outputs()
                ),
            })?;
        let mut out = vec![0.0_f64; expected_out];
        self.predict_block_into(view, raw_margin, &mut out, pool)?;
        Ok(out)
    }

    fn validate_shared_topology_tables(
        &self,
        n_logical_trees: usize,
        leaf_vectors: &[f64],
        tree_vector_offsets: &[usize],
        context: &'static str,
    ) -> Result<bool> {
        let num_outputs = self.num_outputs();
        let expected_trees =
            n_logical_trees
                .checked_mul(num_outputs)
                .ok_or_else(|| ArborError::InvalidData {
                    context,
                    reason: format!(
                        "n_logical_trees ({n_logical_trees}) * num_outputs ({num_outputs}) overflows usize"
                    ),
                })?;
        let trees = self.require_flat_scalar_trees(context)?;
        if trees.len() != expected_trees {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: expected_trees,
                actual: trees.len(),
            });
        }
        if tree_vector_offsets.len() != n_logical_trees {
            return Err(ArborError::ShapeMismatch {
                context,
                expected: n_logical_trees,
                actual: tree_vector_offsets.len(),
            });
        }
        let mut all_fast_numerical = true;
        for (t, &off) in tree_vector_offsets.iter().enumerate() {
            let tree = &trees[t * num_outputs];
            all_fast_numerical &= tree.is_fast_numerical();
            let table_len = (tree.num_leaves() as usize)
                .checked_mul(num_outputs)
                .ok_or_else(|| ArborError::InvalidData {
                    context,
                    reason: format!("leaf vector table length overflows usize for tree {t}"),
                })?;
            let end = off
                .checked_add(table_len)
                .ok_or_else(|| ArborError::InvalidData {
                    context,
                    reason: format!("leaf vector offset overflows usize for tree {t}"),
                })?;
            if end > leaf_vectors.len() {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!(
                        "tree {t} leaf vector range {off}..{end} exceeds leaf_vectors.len() ({})",
                        leaf_vectors.len()
                    ),
                });
            }
        }
        Ok(all_fast_numerical)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_validated_shared_matrix_into<M: MatrixRows>(
        &self,
        n_logical_trees: usize,
        leaf_vectors: &[f64],
        tree_vector_offsets: &[usize],
        all_fast_numerical: bool,
        matrix: &M,
        raw_margin: bool,
        out: &mut [f64],
        pool: Option<&ThreadPool>,
        context: &'static str,
    ) -> Result<()> {
        let n_rows = matrix.n_rows();
        let num_outputs = self.num_outputs();
        let trees = self.require_flat_scalar_trees(context)?;
        let base_scores = self.base_scores();
        let post_transform = self.post_transform();
        let min_grain = infer_min_grain(n_rows, n_logical_trees);
        let row_tile = matrix.preferred_row_tile(num_outputs);
        let max_chunk_rows = row_tile.max(MAX_CHUNK_AMORTIZE_ROWS);
        let simd_mode = PredictSimdMode::detect();
        let simd_lanes = simd_mode.simd_f32_lanes(matrix);

        if all_fast_numerical {
            if !any_shared_tree_uses_array_scratch(
                trees,
                n_logical_trees,
                num_outputs,
                n_rows.min(max_chunk_rows),
                simd_lanes,
            ) {
                parallel_for_each_row_out_with(
                    pool,
                    n_rows,
                    num_outputs,
                    min_grain,
                    row_tile,
                    out,
                    || (),
                    |_, chunk_start, chunk| {
                        eval_tile_shared_numerical_pointer_only(
                            trees,
                            n_logical_trees,
                            leaf_vectors,
                            tree_vector_offsets,
                            base_scores,
                            post_transform,
                            raw_margin,
                            matrix,
                            chunk_start,
                            chunk,
                        );
                    },
                );
                return Ok(());
            }
            parallel_for_each_row_out_with(
                pool,
                n_rows,
                num_outputs,
                min_grain,
                max_chunk_rows,
                out,
                ArrayTreeScratch::new,
                |scratch, chunk_start, chunk| {
                    let chunk_rows = chunk.len() / num_outputs;
                    let mut tile_off = 0usize;
                    while tile_off < chunk_rows {
                        let tile_len = (chunk_rows - tile_off).min(max_chunk_rows);
                        let tile_out =
                            &mut chunk[tile_off * num_outputs..(tile_off + tile_len) * num_outputs];
                        eval_tile_shared_numerical(
                            trees,
                            n_logical_trees,
                            leaf_vectors,
                            tree_vector_offsets,
                            base_scores,
                            post_transform,
                            raw_margin,
                            matrix,
                            chunk_start + tile_off,
                            tile_out,
                            scratch,
                            simd_mode,
                        );
                        tile_off += tile_len;
                    }
                },
            );
            return Ok(());
        }

        #[cfg(not(miri))]
        let cat_tile = row_tile.max(256);
        #[cfg(miri)]
        let cat_tile = row_tile;
        let earliest_err_row = AtomicUsize::new(usize::MAX);
        parallel_for_each_row_out_with(
            pool,
            n_rows,
            num_outputs,
            min_grain,
            cat_tile,
            out,
            ArrayTreeScratch::new,
            |scratch, chunk_start, chunk| {
                let chunk_rows = chunk.len() / num_outputs;
                let mut tile_off = 0usize;
                while tile_off < chunk_rows {
                    let global_start = chunk_start + tile_off;
                    if global_start >= earliest_err_row.load(Ordering::Relaxed) {
                        break;
                    }
                    let tile_len = (chunk_rows - tile_off).min(cat_tile);
                    let tile_out =
                        &mut chunk[tile_off * num_outputs..(tile_off + tile_len) * num_outputs];
                    eval_tile_shared_categorical(
                        trees,
                        n_logical_trees,
                        leaf_vectors,
                        tree_vector_offsets,
                        base_scores,
                        post_transform,
                        raw_margin,
                        matrix,
                        global_start,
                        global_start,
                        tile_out,
                        &earliest_err_row,
                        scratch,
                        simd_mode,
                    );
                    tile_off += tile_len;
                }
            },
        );

        let failed_row = earliest_err_row.load(Ordering::Relaxed);
        if failed_row != usize::MAX {
            let row = matrix.row(failed_row);
            for t in 0..n_logical_trees {
                if let Err((feat, val)) = eval_tree_general_leaf(&trees[t * num_outputs], row) {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "categorical feature {feat} at row {failed_row} requires an integer value, got {val}"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_validated_shared_col_major_transposed_buf_into<
        T: PredictFloat,
        const BUF_LEN: usize,
    >(
        &self,
        n_logical_trees: usize,
        leaf_vectors: &[f64],
        tree_vector_offsets: &[usize],
        all_fast_numerical: bool,
        view: ColMajorView<'_, T>,
        raw_margin: bool,
        out: &mut [f64],
        pool: Option<&ThreadPool>,
        context: &'static str,
    ) -> Result<()> {
        let n_rows = view.n_rows();
        let n_cols = view.n_cols();
        let num_outputs = self.num_outputs();
        let trees = self.require_flat_scalar_trees(context)?;
        let base_scores = self.base_scores();
        let post_transform = self.post_transform();
        let min_grain = infer_min_grain(n_rows, n_logical_trees);

        let row_stride = linearspan_blas::l1d_tile_row_stride(n_cols);
        let max_rows_in_buf = (BUF_LEN / row_stride).clamp(1, COL_MAJOR_TILE_MAX_ROWS);
        let tile_rows_cap = if max_rows_in_buf >= 8 {
            max_rows_in_buf & !7
        } else {
            max_rows_in_buf
        };

        let general = !all_fast_numerical;
        let simd_mode = PredictSimdMode::detect();
        let earliest_err_row = AtomicUsize::new(usize::MAX);
        let tile_error = OnceLock::new();
        let max_chunk = tile_rows_cap.saturating_mul(4).max(tile_rows_cap);
        parallel_for_each_row_out_with(
            pool,
            n_rows,
            num_outputs,
            min_grain,
            max_chunk,
            out,
            || ([T::ZERO; BUF_LEN], ArrayTreeScratch::new()),
            |(tile_rm, scratch), chunk_start, chunk| {
                let chunk_rows = chunk.len() / num_outputs;
                for tile_off in (0..chunk_rows).step_by(tile_rows_cap) {
                    let global_start = chunk_start + tile_off;
                    if general && global_start >= earliest_err_row.load(Ordering::Relaxed) {
                        break;
                    }
                    let tile_len = (chunk_rows - tile_off).min(tile_rows_cap);
                    let tile_slice = &mut tile_rm[..tile_len * row_stride];
                    if n_logical_trees > 0
                        && let Err(error) = Self::copy_col_major_rows_native(
                            view,
                            global_start,
                            tile_len,
                            row_stride,
                            tile_slice,
                            context,
                        )
                    {
                        tile_error.get_or_init(|| error);
                        break;
                    }
                    let tile_src = RowMajorSource {
                        data: tile_slice,
                        n_rows: tile_len,
                        n_cols: row_stride,
                    };
                    let tile_out =
                        &mut chunk[tile_off * num_outputs..(tile_off + tile_len) * num_outputs];
                    if general {
                        eval_tile_shared_categorical(
                            trees,
                            n_logical_trees,
                            leaf_vectors,
                            tree_vector_offsets,
                            base_scores,
                            post_transform,
                            raw_margin,
                            &tile_src,
                            0,
                            global_start,
                            tile_out,
                            &earliest_err_row,
                            scratch,
                            simd_mode,
                        );
                    } else {
                        eval_tile_shared_numerical(
                            trees,
                            n_logical_trees,
                            leaf_vectors,
                            tree_vector_offsets,
                            base_scores,
                            post_transform,
                            raw_margin,
                            &tile_src,
                            0,
                            tile_out,
                            scratch,
                            simd_mode,
                        );
                    }
                }
            },
        );
        if let Some(error) = tile_error.into_inner() {
            return Err(error);
        }

        let failed_row = earliest_err_row.load(Ordering::Relaxed);
        if failed_row != usize::MAX {
            let row = ColMajorStridedRow {
                view,
                row: failed_row,
            };
            for t in 0..n_logical_trees {
                if let Err((feat, val)) = eval_tree_general_leaf(&trees[t * num_outputs], row) {
                    return Err(ArborError::InvalidData {
                        context,
                        reason: format!(
                            "categorical feature {feat} at row {failed_row} requires an integer value, got {val}"
                        ),
                    });
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_validated_shared_col_major_transposed_into<T: PredictFloat>(
        &self,
        n_logical_trees: usize,
        leaf_vectors: &[f64],
        tree_vector_offsets: &[usize],
        all_fast_numerical: bool,
        view: ColMajorView<'_, T>,
        raw_margin: bool,
        out: &mut [f64],
        pool: Option<&ThreadPool>,
        context: &'static str,
    ) -> Result<()> {
        let n_rows = view.n_rows();
        let num_outputs = self.num_outputs();
        let trees = self.require_flat_scalar_trees(context)?;
        let simd_mode = PredictSimdMode::detect();
        let row_stride_probe = linearspan_blas::l1d_tile_row_stride(view.n_cols());
        let simd_lanes =
            simd_mode.simd_f32_lanes_for_cols(T::as_f32_slice(&[]).is_some(), row_stride_probe);
        if all_fast_numerical
            && n_rows <= COL_MAJOR_MICRO_ROWS
            && !any_shared_tree_uses_array_scratch(
                trees,
                n_logical_trees,
                num_outputs,
                n_rows,
                simd_lanes,
            )
        {
            let base_scores = self.base_scores();
            let post_transform = self.post_transform();
            let min_grain = infer_min_grain(n_rows, n_logical_trees);
            let row_stride = linearspan_blas::l1d_tile_row_stride(view.n_cols());
            let tile_error = OnceLock::new();
            parallel_for_each_row_out_with(
                pool,
                n_rows,
                num_outputs,
                min_grain,
                COL_MAJOR_MICRO_ROWS,
                out,
                || [T::ZERO; COL_MAJOR_MICRO_BUF_LEN],
                |tile_rm, chunk_start, chunk| {
                    let chunk_rows = chunk.len() / num_outputs;
                    let tile_slice = &mut tile_rm[..chunk_rows * row_stride];
                    if n_logical_trees > 0
                        && let Err(error) = Self::copy_col_major_rows_native(
                            view,
                            chunk_start,
                            chunk_rows,
                            row_stride,
                            tile_slice,
                            context,
                        )
                    {
                        tile_error.get_or_init(|| error);
                        return;
                    }
                    let tile_src = RowMajorSource {
                        data: tile_slice,
                        n_rows: chunk_rows,
                        n_cols: row_stride,
                    };
                    eval_tile_shared_numerical_pointer_only(
                        trees,
                        n_logical_trees,
                        leaf_vectors,
                        tree_vector_offsets,
                        base_scores,
                        post_transform,
                        raw_margin,
                        &tile_src,
                        0,
                        chunk,
                    );
                },
            );
            if let Some(error) = tile_error.into_inner() {
                return Err(error);
            }
            return Ok(());
        }
        if n_rows <= COL_MAJOR_TILE_ROWS {
            self.eval_validated_shared_col_major_transposed_buf_into::<T, COL_MAJOR_TILE_BUF_LEN>(
                n_logical_trees,
                leaf_vectors,
                tree_vector_offsets,
                all_fast_numerical,
                view,
                raw_margin,
                out,
                pool,
                context,
            )
        } else {
            self.eval_validated_shared_col_major_transposed_buf_into::<T, COL_MAJOR_STRIPE_BUF_LEN>(
                n_logical_trees,
                leaf_vectors,
                tree_vector_offsets,
                all_fast_numerical,
                view,
                raw_margin,
                out,
                pool,
                context,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_shared_topology_generic_into(
        &self,
        n_logical_trees: usize,
        leaf_vectors: &[f64],
        tree_vector_offsets: &[usize],
        raw_margin: bool,
        view: RowBlockView<'_>,
        out: &mut [f64],
        pool: Option<&ThreadPool>,
        context: &'static str,
    ) -> Result<()> {
        self.validate_batch_shapes(view.n_rows(), view.n_cols(), out.len(), context)?;
        let all_fast_numerical = self.validate_shared_topology_tables(
            n_logical_trees,
            leaf_vectors,
            tree_vector_offsets,
            context,
        )?;
        match view {
            RowBlockView::RowMajorF32(v) => {
                validate_row_major_no_inf(v, pool, context)?;
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.eval_validated_shared_matrix_into(
                    n_logical_trees,
                    leaf_vectors,
                    tree_vector_offsets,
                    all_fast_numerical,
                    &src,
                    raw_margin,
                    out,
                    pool,
                    context,
                )
            }
            RowBlockView::RowMajorF64(v) => {
                validate_row_major_no_inf(v, pool, context)?;
                let src = RowMajorSource {
                    data: v.data(),
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                };
                self.eval_validated_shared_matrix_into(
                    n_logical_trees,
                    leaf_vectors,
                    tree_vector_offsets,
                    all_fast_numerical,
                    &src,
                    raw_margin,
                    out,
                    pool,
                    context,
                )
            }
            RowBlockView::ColMajorF32(v) => {
                validate_col_major_no_inf(v, pool, context)?;
                if v.n_cols() <= COL_MAJOR_TILE_MAX_COLS {
                    return self.eval_validated_shared_col_major_transposed_into(
                        n_logical_trees,
                        leaf_vectors,
                        tree_vector_offsets,
                        all_fast_numerical,
                        v,
                        raw_margin,
                        out,
                        pool,
                        context,
                    );
                }
                if let Some(data) = v.contiguous_data() {
                    let src = ColMajorContigSource {
                        data,
                        n_rows: v.n_rows(),
                        n_cols: v.n_cols(),
                    };
                    self.eval_validated_shared_matrix_into(
                        n_logical_trees,
                        leaf_vectors,
                        tree_vector_offsets,
                        all_fast_numerical,
                        &src,
                        raw_margin,
                        out,
                        pool,
                        context,
                    )
                } else {
                    let src = ColMajorStridedSource { view: v };
                    self.eval_validated_shared_matrix_into(
                        n_logical_trees,
                        leaf_vectors,
                        tree_vector_offsets,
                        all_fast_numerical,
                        &src,
                        raw_margin,
                        out,
                        pool,
                        context,
                    )
                }
            }
            RowBlockView::ColMajorF64(v) => {
                validate_col_major_no_inf(v, pool, context)?;
                if v.n_cols() <= COL_MAJOR_TILE_MAX_COLS {
                    return self.eval_validated_shared_col_major_transposed_into(
                        n_logical_trees,
                        leaf_vectors,
                        tree_vector_offsets,
                        all_fast_numerical,
                        v,
                        raw_margin,
                        out,
                        pool,
                        context,
                    );
                }
                if let Some(data) = v.contiguous_data() {
                    let src = ColMajorContigSource {
                        data,
                        n_rows: v.n_rows(),
                        n_cols: v.n_cols(),
                    };
                    self.eval_validated_shared_matrix_into(
                        n_logical_trees,
                        leaf_vectors,
                        tree_vector_offsets,
                        all_fast_numerical,
                        &src,
                        raw_margin,
                        out,
                        pool,
                        context,
                    )
                } else {
                    let src = ColMajorStridedSource { view: v };
                    self.eval_validated_shared_matrix_into(
                        n_logical_trees,
                        leaf_vectors,
                        tree_vector_offsets,
                        all_fast_numerical,
                        &src,
                        raw_margin,
                        out,
                        pool,
                        context,
                    )
                }
            }
            RowBlockView::CsrF32(v) => {
                validate_csr_no_inf(v, pool, context)?;
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.eval_validated_shared_matrix_into(
                    n_logical_trees,
                    leaf_vectors,
                    tree_vector_offsets,
                    all_fast_numerical,
                    &src,
                    raw_margin,
                    out,
                    pool,
                    context,
                )
            }
            RowBlockView::CsrF64(v) => {
                validate_csr_no_inf(v, pool, context)?;
                let src = CsrSource {
                    n_rows: v.n_rows(),
                    n_cols: v.n_cols(),
                    base: v.base_offset(),
                    indptr: v.indptr(),
                    indices: v.indices(),
                    values: v.values(),
                };
                self.eval_validated_shared_matrix_into(
                    n_logical_trees,
                    leaf_vectors,
                    tree_vector_offsets,
                    all_fast_numerical,
                    &src,
                    raw_margin,
                    out,
                    pool,
                    context,
                )
            }
        }
    }

    /// Pool-free zero-allocation cache-tiled sequential batch inference for shared-topology
    /// multi-output ensembles (such as multiclass CART / Random Forest / ExtraTrees classifiers).
    ///
    /// Traverses each canonical topology tree `self.flat_trees()[t * self.num_outputs()]` (`0..n_logical_trees`)
    /// **once** per row using the same AVX2 `FlatArrayTreeF32`, Hybrid Top-6, and stack-transposed
    /// [`ColMajorView`] kernels as [`Self::predict_block_seq_into`], accumulating each reached leaf's
    /// `self.num_outputs()`-element vector from
    /// `leaf_vectors[tree_vector_offsets[t] + leaf_id * self.num_outputs() ..]` in strict ascending
    /// logical tree order (`0`-ULP bit-identical to [`Self::predict_block_seq_into`]).
    pub fn predict_shared_topology_block_seq_into(
        &self,
        n_logical_trees: usize,
        leaf_vectors: &[f64],
        tree_vector_offsets: &[usize],
        raw_margin: bool,
        view: RowBlockView<'_>,
        out: &mut [f64],
    ) -> Result<()> {
        self.predict_shared_topology_generic_into(
            n_logical_trees,
            leaf_vectors,
            tree_vector_offsets,
            raw_margin,
            view,
            out,
            None,
            "TreeEnsemble::predict_shared_topology_block_seq_into",
        )
    }

    /// Zero-allocation cache-tiled parallel batch inference for shared-topology multi-output
    /// ensembles (such as multiclass CART / Random Forest / ExtraTrees classifiers), bit-for-bit
    /// (`0` ULP) identical to [`Self::predict_shared_topology_block_seq_into`] and
    /// [`Self::predict_block_into`].
    #[allow(clippy::too_many_arguments)]
    pub fn predict_shared_topology_block_into(
        &self,
        n_logical_trees: usize,
        leaf_vectors: &[f64],
        tree_vector_offsets: &[usize],
        raw_margin: bool,
        view: RowBlockView<'_>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.predict_shared_topology_generic_into(
            n_logical_trees,
            leaf_vectors,
            tree_vector_offsets,
            raw_margin,
            view,
            out,
            Some(pool),
            "TreeEnsemble::predict_shared_topology_block_into",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::binning::{BinLookup, BinMapper};
    use crate::config::BinningConfig;
    use crate::dataset::views::test_helpers::{dense_to_col_major, dense_to_csr};
    use crate::rng::Xoshiro256PlusPlus;
    use crate::types::FeatureKind;

    /// Generates a deterministic random valid topological numerical [`FlatTree`] with varied
    /// depth, thresholds (including occasional `+inf`), and mixed `default_left`.
    fn build_random_numerical_tree(
        rng: &mut Xoshiro256PlusPlus,
        n_features: usize,
        target_leaves: usize,
    ) -> FlatTree {
        if target_leaves <= 1 {
            let val = (rng.next_f64() - 0.5) * 0.4;
            return FlatTree::try_stump(n_features, val, None).unwrap();
        }

        // Grow a small binary tree using an explicit node vector in BFS-topological order.
        struct TempNode {
            is_leaf: bool,
            feature: u32,
            threshold: f64,
            default_left: bool,
            left: usize,
            right: usize,
            leaf_value: f64,
            depth: u32,
        }

        let mut temp = vec![TempNode {
            is_leaf: true,
            feature: 0,
            threshold: 0.0,
            default_left: true,
            left: 0,
            right: 0,
            leaf_value: (rng.next_f64() - 0.5) * 0.2,
            depth: 0,
        }];
        let mut leaves = vec![0usize];

        while leaves.len() < target_leaves {
            let pick_pos = (rng.next_u64() as usize) % leaves.len();
            let node_idx = leaves.swap_remove(pick_pos);
            let left_idx = temp.len();
            let right_idx = left_idx + 1;
            let parent_depth = temp[node_idx].depth;

            let feat = ((rng.next_u64() as usize) % n_features) as u32;
            let default_left = (rng.next_u64() & 1) == 0;
            // Occasionally plant a +inf threshold to exercise finite-vs-NaN splits.
            let threshold = if rng.next_u64().is_multiple_of(17) {
                f64::INFINITY
            } else {
                (rng.next_f64() - 0.5) * 4.0
            };

            temp[node_idx].is_leaf = false;
            temp[node_idx].feature = feat;
            temp[node_idx].threshold = threshold;
            temp[node_idx].default_left = default_left;
            temp[node_idx].left = left_idx;
            temp[node_idx].right = right_idx;

            for _ in 0..2 {
                temp.push(TempNode {
                    is_leaf: true,
                    feature: 0,
                    threshold: 0.0,
                    default_left: true,
                    left: 0,
                    right: 0,
                    leaf_value: (rng.next_f64() - 0.5) * 0.25,
                    depth: parent_depth + 1,
                });
            }
            leaves.push(left_idx);
            leaves.push(right_idx);
        }

        let mut next_leaf_id = 0u32;
        let nodes: Vec<TreeNode> = temp
            .iter()
            .map(|tn| {
                let d = tn.depth.min(u32::from(u8::MAX)) as u8;
                if tn.is_leaf {
                    let id = next_leaf_id;
                    next_leaf_id += 1;
                    TreeNode::leaf(tn.leaf_value, id, d)
                } else {
                    TreeNode::numerical_split(
                        tn.feature,
                        tn.threshold,
                        tn.left as u32,
                        tn.right as u32,
                        tn.default_left,
                        d,
                    )
                }
            })
            .collect();

        FlatTree::try_new(n_features, &nodes, None, Vec::new()).unwrap()
    }

    #[test]
    fn m3_t15_exact_le_parity_with_numerical_bin_mapper_and_pos_inf_threshold() {
        let min_sub = f64::from_bits(1); // ~4.94e-324 (5e-324)
        let two_sub = f64::from_bits(2);
        let mut train_col = vec![
            -f64::MAX,
            -1e100,
            -10.0,
            -1.0,
            -min_sub,
            -0.0,
            0.0,
            min_sub,
            two_sub,
            1e-40,
            1.0 - f64::EPSILON,
            1.0,
            1.0 + f64::EPSILON,
            10.0,
            1e100,
            f64::MAX,
            f64::NAN,
        ];
        let mut rng = Xoshiro256PlusPlus::from_seed(0x004D_3354_3135_u64);
        for _ in 0..200 {
            train_col.push((rng.next_f64() - 0.5) * 100.0);
        }

        let cfg = BinningConfig {
            max_bin: 64,
            min_data_in_bin: 1,
            ..BinningConfig::default()
        };
        let mapper = BinMapper::fit_column(&train_col, FeatureKind::Numerical, &cfg).unwrap();
        let upper_bounds = mapper.numerical_upper_bounds().unwrap();
        assert!(upper_bounds.len() >= 4);
        assert_eq!(*upper_bounds.last().unwrap(), f64::INFINITY);

        // Build deterministic probe set: explicit corner floats + exact boundary neighbors + random floats.
        let mut probes = vec![
            -f64::MAX,
            (-f64::MAX).next_up(),
            -1e100,
            -10.0,
            -1.0,
            -min_sub,
            -0.0,
            0.0,
            min_sub,
            two_sub,
            1e-40,
            1.0_f64.next_down(),
            1.0,
            1.0_f64.next_up(),
            10.0,
            1e100,
            f64::MAX.next_down(),
            f64::MAX,
        ];
        for &ub in upper_bounds {
            if ub.is_finite() {
                probes.push(ub.next_down());
                probes.push(ub);
                probes.push(ub.next_up());
            }
        }

        #[cfg(miri)]
        const RAND_PROBES: usize = 256;
        #[cfg(not(miri))]
        const RAND_PROBES: usize = 10_000;

        for _ in 0..RAND_PROBES {
            let candidate = f64::from_bits(rng.next_u64());
            if candidate.is_finite() {
                probes.push(candidate);
            }
        }

        // Verify iff theorem across every threshold bin (including final ub == +inf).
        #[cfg(miri)]
        let thresh_indices: Vec<usize> = {
            let last = upper_bounds.len() - 1;
            vec![0, 1, last / 2, last - 1, last]
        };
        #[cfg(not(miri))]
        let thresh_indices: Vec<usize> = (0..upper_bounds.len()).collect();

        for t in thresh_indices {
            let thresh = upper_bounds[t];
            for default_left in [true, false] {
                let nodes = [
                    TreeNode::numerical_split(0, thresh, 1, 2, default_left, 0),
                    TreeNode::leaf(-1.0, 0, 1),
                    TreeNode::leaf(1.0, 1, 1),
                ];
                let tree = FlatTree::try_new(1, &nodes, None, Vec::new()).unwrap();

                for &v in &probes {
                    let leaf_id = tree.predict_leaf_f64(&[v]).unwrap();
                    let expected_left = match mapper.lookup(v).unwrap() {
                        BinLookup::Bin(b) => usize::from(b) <= t,
                        BinLookup::UnseenMissing => unreachable!("finite value always maps to bin"),
                    };
                    assert_eq!(
                        leaf_id == 0,
                        expected_left,
                        "mismatch for t={t}, thresh={thresh:e}, v={v:e} (bits=0x{:016x})",
                        v.to_bits()
                    );
                }

                // NaN must ALWAYS route via default_left (even at threshold == +inf).
                let nan_leaf = tree.predict_leaf_f64(&[f64::NAN]).unwrap();
                assert_eq!(nan_leaf == 0, default_left);
                assert_eq!(
                    tree.predict_row_f64(&[f64::NAN]).unwrap(),
                    if default_left { -1.0 } else { 1.0 }
                );
            }
        }
    }

    #[test]
    fn m3_t16_unseen_nan_routing_and_earliest_inf_rejection_across_layouts_and_threads() {
        // 1. Verify NaN is NEVER coerced to 0.0:
        //    - threshold = -1000.0 (0.0 <= -1000.0 is false), default_left = true -> NaN MUST go LEFT!
        //    - threshold = +1000.0 (0.0 <= +1000.0 is true),  default_left = false -> NaN MUST go RIGHT!
        let tree_dl_true = FlatTree::try_new(
            2,
            &[
                TreeNode::numerical_split(0, -1000.0, 1, 2, true, 0),
                TreeNode::leaf(-10.0, 0, 1),
                TreeNode::leaf(10.0, 1, 1),
            ],
            None,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(tree_dl_true.predict_row_f64(&[0.0, 0.0]).unwrap(), 10.0);
        assert_eq!(
            tree_dl_true.predict_row_f64(&[f64::NAN, 0.0]).unwrap(),
            -10.0
        );
        assert_eq!(
            tree_dl_true.predict_row_f32(&[f32::NAN, 0.0]).unwrap(),
            -10.0
        );

        let tree_dl_false = FlatTree::try_new(
            2,
            &[
                TreeNode::numerical_split(0, 1000.0, 1, 2, false, 0),
                TreeNode::leaf(-20.0, 0, 1),
                TreeNode::leaf(20.0, 1, 1),
            ],
            None,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(tree_dl_false.predict_row_f64(&[0.0, 0.0]).unwrap(), -20.0);
        assert_eq!(
            tree_dl_false.predict_row_f64(&[f64::NAN, 0.0]).unwrap(),
            20.0
        );
        assert_eq!(
            tree_dl_false.predict_row_f32(&[f32::NAN, 0.0]).unwrap(),
            20.0
        );

        // Single-row ±inf rejected even in UNUSED feature column (col 1), reporting earliest col.
        let err_single = tree_dl_true
            .predict_row_f64(&[0.0, f64::NEG_INFINITY])
            .unwrap_err();
        assert!(matches!(
            err_single,
            ArborError::InvalidFloat { index: 1, value, .. } if value == f64::NEG_INFINITY
        ));

        // 2. Batch ±inf lexicographically earliest (row, col) across RowMajor, ColMajor, CSR on 1T & 4T.
        #[cfg(miri)]
        const N_ROWS: usize = 48;
        #[cfg(miri)]
        const N_COLS: usize = 8;
        #[cfg(not(miri))]
        const N_ROWS: usize = 512;
        #[cfg(not(miri))]
        const N_COLS: usize = 64;

        // Tree only uses feature 0; plant ±inf in unused & used columns across multiple rows and same row.
        let ens = TreeEnsemble::try_new(
            N_COLS,
            vec![0.0],
            PostTransform::Identity,
            vec![
                FlatTree::try_new(
                    N_COLS,
                    &[
                        TreeNode::numerical_split(0, 0.5, 1, 2, true, 0),
                        TreeNode::leaf(-1.0, 0, 1),
                        TreeNode::leaf(1.0, 1, 1),
                    ],
                    None,
                    Vec::new(),
                )
                .unwrap(),
            ],
        )
        .unwrap();

        let early_row = N_ROWS / 3;
        let late_row = (2 * N_ROWS) / 3;
        let early_col = 2usize;
        let same_row_later_col = N_COLS - 1;

        let mut rm_f64 = vec![0.0_f64; N_ROWS * N_COLS];
        for r in 0..N_ROWS {
            rm_f64[r * N_COLS] = (r as f64) * 0.01;
        }
        // Earliest cell: (early_row, early_col) = -inf
        rm_f64[early_row * N_COLS + early_col] = f64::NEG_INFINITY;
        // Same row, later col: (early_row, same_row_later_col) = +inf
        rm_f64[early_row * N_COLS + same_row_later_col] = f64::INFINITY;
        // Later row, col 0: (late_row, 0) = +inf
        rm_f64[late_row * N_COLS] = f64::INFINITY;

        let rm_f32: Vec<f32> = rm_f64.iter().map(|&v| v as f32).collect();
        let cm_f64 = dense_to_col_major(&rm_f64, N_ROWS, N_COLS);
        let cm_f32 = dense_to_col_major(&rm_f32, N_ROWS, N_COLS);
        let (csr_ip64, csr_idx64, csr_val64) = dense_to_csr(&rm_f64, N_ROWS, N_COLS);
        let (csr_ip32, csr_idx32, csr_val32) = dense_to_csr(&rm_f32, N_ROWS, N_COLS);

        let v_rm64 = RowMajorView::try_new(&rm_f64, N_ROWS, N_COLS).unwrap();
        let v_rm32 = RowMajorView::try_new(&rm_f32, N_ROWS, N_COLS).unwrap();
        let v_cm64 = ColMajorView::try_new(&cm_f64, N_ROWS, N_COLS).unwrap();
        let v_cm32 = ColMajorView::try_new(&cm_f32, N_ROWS, N_COLS).unwrap();
        let v_csr64 = CsrView::try_new(N_ROWS, N_COLS, &csr_ip64, &csr_idx64, &csr_val64).unwrap();
        let v_csr32 = CsrView::try_new(N_ROWS, N_COLS, &csr_ip32, &csr_idx32, &csr_val32).unwrap();

        let expected_idx = early_row * N_COLS + early_col;
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();

        for pool in [&pool1, &pool4] {
            for block in [
                RowBlockView::from(v_rm64),
                RowBlockView::from(v_rm32),
                RowBlockView::from(v_cm64),
                RowBlockView::from(v_cm32),
                RowBlockView::from(v_csr64),
                RowBlockView::from(v_csr32),
            ] {
                let mut out = vec![42.0_f64; N_ROWS];
                let err = ens
                    .predict_block_into(block, false, &mut out, pool)
                    .unwrap_err();
                assert!(
                    matches!(
                        err,
                        ArborError::InvalidFloat { index, value, .. }
                            if index == expected_idx && value == f64::NEG_INFINITY
                    ),
                    "expected InvalidFloat at ({early_row}, {early_col}) -> index={expected_idx}, got {err:?}"
                );
                // Output buffer must remain completely untouched on upfront validation failure.
                assert!(out.iter().all(|&x| x == 42.0_f64));
            }

            // Also verify strided ColMajorView and row-sliced CsrView (indptr[0] > 0).
            let slice_start = 5usize;
            let sliced_rows = N_ROWS - slice_start;
            let expected_sliced_idx = (early_row - slice_start) * N_COLS + early_col;
            for sliced_block in [
                RowBlockView::from(v_cm64.slice_rows(slice_start..N_ROWS).unwrap()),
                RowBlockView::from(v_csr64.slice_rows(slice_start..N_ROWS).unwrap()),
            ] {
                let mut out = vec![99.0_f64; sliced_rows];
                let err = ens
                    .predict_block_into(sliced_block, false, &mut out, pool)
                    .unwrap_err();
                assert!(
                    matches!(
                        err,
                        ArborError::InvalidFloat { index, value, .. }
                            if index == expected_sliced_idx && value == f64::NEG_INFINITY
                    ),
                    "sliced view mismatch: expected {expected_sliced_idx}, got {err:?}"
                );
                assert!(out.iter().all(|&x| x == 99.0_f64));
            }
        }
    }

    /// Asserts 0-ULP bit-exact equality on all native runs and on every non-transcendental path
    /// under Miri. Under Miri, libm `f64::exp()` intentionally injects non-deterministic ±16 ULP
    /// perturbation across calls, so transcendental (`Sigmoid`/`Softmax`) comparisons under Miri
    /// verify tight numerical agreement (`<= 1e-13`) while raw margins remain strictly 0-ULP.
    fn assert_pred_match(got: f64, exp: f64, uses_exp: bool, ctx: &str) {
        #[cfg(not(miri))]
        {
            let _ = uses_exp;
            assert_eq!(
                got.to_bits(),
                exp.to_bits(),
                "{ctx}: got={got:?} (0x{:016x}), exp={exp:?} (0x{:016x})",
                got.to_bits(),
                exp.to_bits()
            );
        }
        #[cfg(miri)]
        {
            if !uses_exp {
                assert_eq!(
                    got.to_bits(),
                    exp.to_bits(),
                    "{ctx}: raw margin must be 0-ULP bit-exact even under Miri"
                );
            } else {
                let diff = (got - exp).abs();
                let tol = 1e-13 * exp.abs().max(1.0);
                assert!(
                    diff <= tol,
                    "{ctx}: transcendental mismatch under Miri: got={got:?}, exp={exp:?}, diff={diff:e}, tol={tol:e}"
                );
            }
        }
    }

    #[test]
    fn m3_t17_batch_vs_single_row_and_1t_nt_bit_exact_parity() {
        #[cfg(miri)]
        const N_TREES: usize = 33;
        #[cfg(miri)]
        const N_ROWS: usize = 67;
        #[cfg(not(miri))]
        const N_TREES: usize = 150;
        #[cfg(not(miri))]
        const N_ROWS: usize = 300;
        const N_COLS: usize = 12;

        let mut rng = Xoshiro256PlusPlus::from_seed(0x004D_3354_3137_u64);
        let mut trees = Vec::with_capacity(N_TREES);
        for t in 0..N_TREES {
            // Mix stumps, shallow, and deeper asymmetric trees across multiple 32-tree tiles.
            #[cfg(miri)]
            let target_leaves = match t % 4 {
                0 => 1,
                1 => 3,
                2 => 4,
                _ => 5,
            };
            #[cfg(not(miri))]
            let target_leaves = match t % 5 {
                0 => 1,
                1 => 4,
                2 => 9,
                3 => 16,
                _ => 23,
            };
            trees.push(build_random_numerical_tree(&mut rng, N_COLS, target_leaves));
        }

        // Generate sparse-ish data with ~50% exact 0.0 (to exercise CSR omission), -0.0, subnormals, and ~10% NaNs.
        let mut rm_f64 = Vec::with_capacity(N_ROWS * N_COLS);
        for _ in 0..(N_ROWS * N_COLS) {
            let draw = rng.next_u64() % 20;
            let val = match draw {
                0..=9 => 0.0,
                10 => -0.0,
                11 => f64::NAN,
                12 => f64::from_bits(1),
                _ => (rng.next_f64() - 0.5) * 6.0,
            };
            rm_f64.push(val);
        }
        let rm_f32: Vec<f32> = rm_f64.iter().map(|&v| v as f32).collect();

        let cm_f64 = dense_to_col_major(&rm_f64, N_ROWS, N_COLS);
        let cm_f32 = dense_to_col_major(&rm_f32, N_ROWS, N_COLS);
        let (ip64, idx64, val64) = dense_to_csr(&rm_f64, N_ROWS, N_COLS);
        let (ip32, idx32, val32) = dense_to_csr(&rm_f32, N_ROWS, N_COLS);

        let v_rm64 = RowMajorView::try_new(&rm_f64, N_ROWS, N_COLS).unwrap();
        let v_rm32 = RowMajorView::try_new(&rm_f32, N_ROWS, N_COLS).unwrap();
        let v_cm64 = ColMajorView::try_new(&cm_f64, N_ROWS, N_COLS).unwrap();
        let v_cm32 = ColMajorView::try_new(&cm_f32, N_ROWS, N_COLS).unwrap();
        let v_csr64 = CsrView::try_new(N_ROWS, N_COLS, &ip64, &idx64, &val64).unwrap();
        let v_csr32 = CsrView::try_new(N_ROWS, N_COLS, &ip32, &idx32, &val32).unwrap();

        #[cfg(miri)]
        let thread_counts = [1usize, 4];
        #[cfg(not(miri))]
        let thread_counts = [1usize, 2, 4, 8];
        let pools: Vec<ThreadPool> = thread_counts
            .iter()
            .map(|&n| ThreadPool::new(n).unwrap())
            .collect();

        #[cfg(miri)]
        let modes = [
            (PostTransform::Identity, true),
            (PostTransform::Sigmoid, false),
        ];
        #[cfg(not(miri))]
        let modes = [
            (PostTransform::Identity, true),
            (PostTransform::Identity, false),
            (PostTransform::Sigmoid, true),
            (PostTransform::Sigmoid, false),
        ];

        for (transform, raw_margin) in modes {
            let ens =
                TreeEnsemble::try_new(N_COLS, vec![-0.375], transform, trees.clone()).unwrap();
            let uses_exp = !raw_margin && transform == PostTransform::Sigmoid;

            // Single-row f64 and f32 golden references.
            let ref_f64: Vec<f64> = (0..N_ROWS)
                .map(|r| {
                    let row = &rm_f64[r * N_COLS..(r + 1) * N_COLS];
                    if raw_margin {
                        ens.predict_row_raw_f64(row).unwrap()
                    } else {
                        ens.predict_row_f64(row).unwrap()
                    }
                })
                .collect();
            let ref_f32: Vec<f64> = (0..N_ROWS)
                .map(|r| {
                    let row = &rm_f32[r * N_COLS..(r + 1) * N_COLS];
                    if raw_margin {
                        ens.predict_row_raw_f32(row).unwrap()
                    } else {
                        ens.predict_row_f32(row).unwrap()
                    }
                })
                .collect();

            for pool in &pools {
                let mut out = vec![0.0_f64; N_ROWS];

                // Direct RowMajorF32 / RowMajorF64 entry points.
                ens.predict_row_major_f32_into(v_rm32, raw_margin, &mut out, pool)
                    .unwrap();
                for (r, (&got, &exp)) in out.iter().zip(&ref_f32).enumerate() {
                    assert_pred_match(
                        got,
                        exp,
                        uses_exp,
                        &format!("RowMajorF32 row={r} threads={}", pool.num_threads()),
                    );
                }

                ens.predict_row_major_f64_into(v_rm64, raw_margin, &mut out, pool)
                    .unwrap();
                for (r, (&got, &exp)) in out.iter().zip(&ref_f64).enumerate() {
                    assert_pred_match(
                        got,
                        exp,
                        uses_exp,
                        &format!("RowMajorF64 row={r} threads={}", pool.num_threads()),
                    );
                }

                // Polymorphic RowBlockView across RowMajor, ColMajor, and CSR (f32 & f64).
                #[cfg(miri)]
                let blocks: [(RowBlockView<'_>, &Vec<f64>); 2] = [
                    (RowBlockView::from(v_cm32), &ref_f32),
                    (RowBlockView::from(v_csr32), &ref_f32),
                ];
                #[cfg(not(miri))]
                let blocks: [(RowBlockView<'_>, &Vec<f64>); 6] = [
                    (RowBlockView::from(v_rm32), &ref_f32),
                    (RowBlockView::from(v_cm32), &ref_f32),
                    (RowBlockView::from(v_csr32), &ref_f32),
                    (RowBlockView::from(v_rm64), &ref_f64),
                    (RowBlockView::from(v_cm64), &ref_f64),
                    (RowBlockView::from(v_csr64), &ref_f64),
                ];

                for (block, expected) in blocks {
                    out.fill(f64::NAN);
                    ens.predict_block_into(block, raw_margin, &mut out, pool)
                        .unwrap();
                    for (r, (&got, &exp)) in out.iter().zip(expected).enumerate() {
                        assert_pred_match(
                            got,
                            exp,
                            uses_exp,
                            &format!("block row={r} threads={}", pool.num_threads()),
                        );
                    }
                }

                // Strided ColMajorView & offset CSR sub-view (non-multiple of 4 & 64).
                let sub_range = 3..(N_ROWS - 2);
                let sub_len = sub_range.len();
                let mut sub_out = vec![0.0_f64; sub_len];
                for sub_block in [
                    RowBlockView::from(v_cm64.slice_rows(sub_range.clone()).unwrap()),
                    RowBlockView::from(v_csr64.slice_rows(sub_range.clone()).unwrap()),
                ] {
                    ens.predict_block_into(sub_block, raw_margin, &mut sub_out, pool)
                        .unwrap();
                    for (i, (&got, &exp)) in
                        sub_out.iter().zip(&ref_f64[sub_range.clone()]).enumerate()
                    {
                        assert_pred_match(got, exp, uses_exp, &format!("sliced row={i}"));
                    }
                }
            }
        }
    }

    #[test]
    fn categorical_bitset_routing_and_error_parity() {
        // 2-word bitset on feature 0: categories {0, 2, 63, 64, 127} route LEFT; all others RIGHT.
        // default_left = false for root, default_left = true for child 2 (1-word bitset on feature 1: {1}).
        let word0 = (1u64 << 0) | (1u64 << 2) | (1u64 << 63);
        let word1 = (1u64 << 0) | (1u64 << 63); // codes 64 and 127
        let word2 = 1u64 << 1; // code 1 on feature 1
        let nodes = vec![
            TreeNode::categorical_split(0, 0, 2, 1, 2, false, 0),
            TreeNode::leaf(10.0, 0, 1),
            TreeNode::categorical_split(1, 2, 1, 3, 4, true, 1),
            TreeNode::leaf(20.0, 1, 2),
            TreeNode::leaf(30.0, 2, 2),
        ];
        let tree = FlatTree::try_new(2, &nodes, None, vec![word0, word1, word2]).unwrap();
        let ens = TreeEnsemble::try_new(2, vec![0.5], PostTransform::Identity, vec![tree.clone()])
            .unwrap();

        let cases: &[([f64; 2], f64, u32)] = &[
            ([0.0, 5.0], 10.0, 0),              // cat 0 in bitset -> left
            ([-0.0, 5.0], 10.0, 0), // -0.0 canonicalized to 0 -> left (NOT negative missing!)
            ([2.0, 5.0], 10.0, 0),  // cat 2 -> left
            ([63.0, 5.0], 10.0, 0), // cat 63 (word0 high bit) -> left
            ([64.0, 5.0], 10.0, 0), // cat 64 (word1 bit 0) -> left
            ([127.0, 5.0], 10.0, 0), // cat 127 (word1 high bit) -> left
            ([1.0, 1.0], 20.0, 1),  // cat 1 -> right, then feat1 cat 1 -> left
            ([1.0, 2.0], 30.0, 2),  // cat 1 -> right, then feat1 cat 2 -> right
            ([128.0, f64::NAN], 20.0, 1), // unseen cat 128 -> default_left=false (right); NaN -> default_left=true (left)
            ([-1.0, -3.0], 20.0, 1),      // negative cat -> default_left
            ([5_000_000_000.0, 99.0], 20.0, 1), // > u32::MAX -> default_left; cat 99 >= 64 -> default_left=true
            ([f64::NAN, 0.0], 30.0, 2),         // NaN -> right; cat 0 not in {1} -> right
        ];

        for &(row, expected_leaf_val, expected_leaf_id) in cases {
            assert_eq!(tree.predict_row_f64(&row).unwrap(), expected_leaf_val);
            assert_eq!(tree.predict_leaf_f64(&row).unwrap(), expected_leaf_id);
            assert_eq!(ens.predict_row_f64(&row).unwrap(), 0.5 + expected_leaf_val);
        }

        // Batch parity across RowMajor, ColMajor, CSR on 1T & 4T (repeat cases to hit multi-thread).
        let n_rows = cases.len() * 6;
        let mut rm = Vec::with_capacity(n_rows * 2);
        let mut expected = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            let (row, leaf_val, _) = cases[i % cases.len()];
            rm.extend_from_slice(&row);
            expected.push(0.5 + leaf_val);
        }
        let cm = dense_to_col_major(&rm, n_rows, 2);
        let (ip, idx, vals) = dense_to_csr(&rm, n_rows, 2);

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        for pool in [&pool1, &pool4] {
            for block in [
                RowBlockView::from(RowMajorView::try_new(&rm, n_rows, 2).unwrap()),
                RowBlockView::from(ColMajorView::try_new(&cm, n_rows, 2).unwrap()),
                RowBlockView::from(CsrView::try_new(n_rows, 2, &ip, &idx, &vals).unwrap()),
            ] {
                let got = ens.predict_block(block, false, pool).unwrap();
                for (r, (&g, &e)) in got.iter().zip(&expected).enumerate() {
                    assert_eq!(g.to_bits(), e.to_bits(), "cat batch mismatch at row {r}");
                }
            }
        }

        // Fractional float reaching categorical node rejected deterministically in single & batch.
        assert!(matches!(
            tree.predict_row_f64(&[1.5, 0.0]),
            Err(ArborError::InvalidData { .. })
        ));
        let mut bad_rm = rm.clone();
        bad_rm[11 * 2] = 2.25;
        bad_rm[37 * 2] = -0.5;
        let bad_view = RowMajorView::try_new(&bad_rm, n_rows, 2).unwrap();
        let err1 = ens
            .predict_block(bad_view.into(), false, &pool1)
            .unwrap_err();
        let err4 = ens
            .predict_block(bad_view.into(), false, &pool4)
            .unwrap_err();
        assert_eq!(err1, err4);
        assert!(matches!(
            err1,
            ArborError::InvalidData { ref reason, .. } if reason.contains("row 11")
        ));
    }

    #[test]
    fn multi_output_softmax_and_empty_ensemble_parity() {
        const N_CLASSES: usize = 3;
        const N_COLS: usize = 6;
        #[cfg(miri)]
        const N_ROWS: usize = 19;
        #[cfg(miri)]
        const TARGET_LEAVES: usize = 3;
        #[cfg(not(miri))]
        const N_ROWS: usize = 135;
        #[cfg(not(miri))]
        const TARGET_LEAVES: usize = 7;

        let mut rng = Xoshiro256PlusPlus::from_seed(0x0053_4F46_544D_4158_u64);
        // 33 (Miri) or 36 (native) trees = multiple rounds x 3 classes (> 1 tree tile of 32).
        #[cfg(miri)]
        const N_TREES: usize = 33;
        #[cfg(not(miri))]
        const N_TREES: usize = 36;
        let trees: Vec<FlatTree> = (0..N_TREES)
            .map(|_| build_random_numerical_tree(&mut rng, N_COLS, TARGET_LEAVES))
            .collect();

        // Large base_scores (+500, +501, +499) verify overflow-free max-shifted softmax.
        let ens = TreeEnsemble::try_new(
            N_COLS,
            vec![500.0, 501.0, 499.0],
            PostTransform::Softmax,
            trees,
        )
        .unwrap();

        // Scalar single-output helpers reject multi-output ensemble.
        assert!(matches!(
            ens.predict_row_f64(&[0.0; N_COLS]),
            Err(ArborError::ShapeMismatch {
                expected: 1,
                actual: 3,
                ..
            })
        ));

        let mut rm = Vec::with_capacity(N_ROWS * N_COLS);
        for _ in 0..(N_ROWS * N_COLS) {
            let v = if rng.next_u64().is_multiple_of(3) {
                0.0
            } else {
                (rng.next_f64() - 0.5) * 4.0
            };
            rm.push(v);
        }
        let cm = dense_to_col_major(&rm, N_ROWS, N_COLS);
        let (ip, idx, vals) = dense_to_csr(&rm, N_ROWS, N_COLS);

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();

        for raw_margin in [true, false] {
            let mut single_ref = vec![0.0_f64; N_ROWS * N_CLASSES];
            for r in 0..N_ROWS {
                let row = &rm[r * N_COLS..(r + 1) * N_COLS];
                let out_slice = &mut single_ref[r * N_CLASSES..(r + 1) * N_CLASSES];
                if raw_margin {
                    ens.predict_row_raw_f64_into(row, out_slice).unwrap();
                } else {
                    ens.predict_row_f64_into(row, out_slice).unwrap();
                    let sum: f64 = out_slice.iter().sum();
                    assert!(
                        (sum - 1.0).abs() < 1e-14,
                        "softmax row {r} sum={sum}, probs={out_slice:?}"
                    );
                    assert!(
                        out_slice
                            .iter()
                            .all(|&p| p.is_finite() && (0.0..=1.0).contains(&p))
                    );
                }
            }

            for pool in [&pool1, &pool4] {
                for block in [
                    RowBlockView::from(RowMajorView::try_new(&rm, N_ROWS, N_COLS).unwrap()),
                    RowBlockView::from(ColMajorView::try_new(&cm, N_ROWS, N_COLS).unwrap()),
                    RowBlockView::from(CsrView::try_new(N_ROWS, N_COLS, &ip, &idx, &vals).unwrap()),
                ] {
                    let got = ens.predict_block(block, raw_margin, pool).unwrap();
                    for (i, (&g, &e)) in got.iter().zip(&single_ref).enumerate() {
                        assert_pred_match(g, e, !raw_margin, &format!("softmax idx={i}"));
                    }
                }
            }
        }

        // Empty (0-tree) ensemble produces exact base_scores / PostTransform(base_scores).
        let empty_sig = TreeEnsemble::try_empty(2, vec![0.0], PostTransform::Sigmoid).unwrap();
        assert_eq!(empty_sig.predict_row_raw_f64(&[1.0, 2.0]).unwrap(), 0.0);
        assert_pred_match(
            empty_sig.predict_row_f64(&[1.0, 2.0]).unwrap(),
            0.5,
            true,
            "empty_sig single",
        );
        let small = RowMajorView::try_new(&[1.0_f64, 2.0, 3.0, 4.0], 2, 2).unwrap();
        let raw_b = empty_sig.predict_block(small.into(), true, &pool1).unwrap();
        let prob_b = empty_sig
            .predict_block(small.into(), false, &pool4)
            .unwrap();
        assert_eq!(raw_b, vec![0.0, 0.0]);
        for (i, &p) in prob_b.iter().enumerate() {
            assert_pred_match(p, 0.5, true, &format!("empty_sig batch {i}"));
        }
    }

    #[test]
    fn extreme_sigmoid_margins_and_shape_mismatches() {
        for (margin, expected_approx) in [
            (-10_000.0, 0.0),
            (-500.0, 0.0),
            (0.0, 0.5),
            (500.0, 1.0),
            (10_000.0, 1.0),
        ] {
            let ens = TreeEnsemble::try_empty(2, vec![margin], PostTransform::Sigmoid).unwrap();
            let p = ens.predict_row_f64(&[0.0, 0.0]).unwrap();
            assert!(p.is_finite() && (0.0..=1.0).contains(&p));
            assert!((p - expected_approx).abs() < 1e-12);
        }

        let ens = TreeEnsemble::try_empty(3, vec![1.0], PostTransform::Identity).unwrap();
        let pool = ThreadPool::new(1).unwrap();

        // Wrong row length.
        assert!(matches!(
            ens.predict_row_f32(&[0.0, 0.0]),
            Err(ArborError::ShapeMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));
        assert!(matches!(
            ens.predict_row_f32_into(&[0.0, 0.0, 0.0], &mut [0.0, 0.0]),
            Err(ArborError::ShapeMismatch {
                expected: 1,
                actual: 2,
                ..
            })
        ));

        // Wrong view column count & wrong out slice length.
        let bad_cols = RowMajorView::try_new(&[0.0_f32; 4], 2, 2).unwrap();
        assert!(matches!(
            ens.predict_row_major_f32_into(bad_cols, false, &mut [0.0; 2], &pool),
            Err(ArborError::ShapeMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));
        let ok_view = RowMajorView::try_new(&[0.0_f32; 6], 2, 3).unwrap();
        assert!(matches!(
            ens.predict_row_major_f32_into(ok_view, false, &mut [0.0; 3], &pool),
            Err(ArborError::ShapeMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ));
    }

    // M5-T01
    #[test]
    fn m5_t01_post_transform_exp_extreme_margins_and_batch_parity() {
        // Extreme margin clamping in exp_link_f64: strictly positive and finite everywhere.
        let min_exp = (-500.0_f64).exp();
        let max_exp = 500.0_f64.exp();
        for &margin in &[-10_000.0_f64, -500.0, -5.0, 0.0, 2.5, 500.0, 10_000.0] {
            let v = exp_link_f64(margin);
            assert!(v.is_finite() && v > 0.0, "exp_link_f64({margin}) = {v}");
            let ens = TreeEnsemble::try_empty(2, vec![margin], PostTransform::Exp).unwrap();
            let got = ens.predict_row_f64(&[0.0, 0.0]).unwrap();
            assert_pred_match(got, v, true, &format!("exp empty margin={margin}"));
            let mut buf = [0.0_f64; 1];
            ens.predict_row_f32_into(&[0.0, 0.0], &mut buf).unwrap();
            assert_pred_match(buf[0], v, true, &format!("exp into margin={margin}"));
        }
        assert_pred_match(exp_link_f64(-10_000.0), min_exp, true, "exp lower clamp");
        assert_pred_match(exp_link_f64(10_000.0), max_exp, true, "exp upper clamp");

        // Single-row vs RowMajor / ColMajor / CSR batch parity on 1T & 4T.
        #[cfg(miri)]
        const N_ROWS: usize = 24;
        #[cfg(miri)]
        const N_TREES: usize = 8;
        #[cfg(not(miri))]
        const N_ROWS: usize = 160;
        #[cfg(not(miri))]
        const N_TREES: usize = 40;
        const N_COLS: usize = 6;

        let mut rng = Xoshiro256PlusPlus::from_seed(0x004D_3545_5850_u64);
        let trees: Vec<FlatTree> = (0..N_TREES)
            .map(|t| build_random_numerical_tree(&mut rng, N_COLS, 3 + (t % 5)))
            .collect();
        let ens = TreeEnsemble::try_new(N_COLS, vec![0.4], PostTransform::Exp, trees).unwrap();

        let mut rm_f64 = Vec::with_capacity(N_ROWS * N_COLS);
        for _ in 0..(N_ROWS * N_COLS) {
            let v = if rng.next_u64().is_multiple_of(4) {
                0.0
            } else {
                (rng.next_f64() - 0.5) * 4.0
            };
            rm_f64.push(v);
        }
        let rm_f32: Vec<f32> = rm_f64.iter().map(|&v| v as f32).collect();
        let cm_f64 = dense_to_col_major(&rm_f64, N_ROWS, N_COLS);
        let (ip64, idx64, val64) = dense_to_csr(&rm_f64, N_ROWS, N_COLS);

        let ref_f64: Vec<f64> = (0..N_ROWS)
            .map(|r| {
                ens.predict_row_f64(&rm_f64[r * N_COLS..(r + 1) * N_COLS])
                    .unwrap()
            })
            .collect();
        let ref_f32: Vec<f64> = (0..N_ROWS)
            .map(|r| {
                ens.predict_row_f32(&rm_f32[r * N_COLS..(r + 1) * N_COLS])
                    .unwrap()
            })
            .collect();
        assert!(ref_f64.iter().all(|&v| v.is_finite() && v > 0.0));

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();

        for pool in [&pool1, &pool4] {
            let got_f32 = ens
                .predict_block(
                    RowBlockView::from(RowMajorView::try_new(&rm_f32, N_ROWS, N_COLS).unwrap()),
                    false,
                    pool,
                )
                .unwrap();
            for (r, (&g, &e)) in got_f32.iter().zip(&ref_f32).enumerate() {
                assert_pred_match(g, e, true, &format!("exp f32 row={r}"));
            }

            for block in [
                RowBlockView::from(RowMajorView::try_new(&rm_f64, N_ROWS, N_COLS).unwrap()),
                RowBlockView::from(ColMajorView::try_new(&cm_f64, N_ROWS, N_COLS).unwrap()),
                RowBlockView::from(
                    CsrView::try_new(N_ROWS, N_COLS, &ip64, &idx64, &val64).unwrap(),
                ),
            ] {
                let got = ens.predict_block(block, false, pool).unwrap();
                for (r, (&g, &e)) in got.iter().zip(&ref_f64).enumerate() {
                    assert_pred_match(g, e, true, &format!("exp f64 row={r}"));
                }
            }
        }
    }

    /// Builds a valid pure-numerical [`FlatTree`] with exact `max_depth() == exact_depth`
    /// (`0..=12`), optionally leaving short-branch leaves at shallower depths alongside deep paths.
    fn build_exact_depth_numerical_tree(
        rng: &mut Xoshiro256PlusPlus,
        n_features: usize,
        exact_depth: usize,
        skewed: bool,
    ) -> FlatTree {
        if exact_depth == 0 {
            let val = (rng.next_f64() - 0.5) * 0.5;
            return FlatTree::try_stump(n_features, val, None).unwrap();
        }

        struct TempNode {
            is_leaf: bool,
            feature: u32,
            threshold: f64,
            default_left: bool,
            left: usize,
            right: usize,
            leaf_value: f64,
            depth: usize,
        }

        let mut temp = vec![TempNode {
            is_leaf: true,
            feature: 0,
            threshold: 0.0,
            default_left: true,
            left: 0,
            right: 0,
            leaf_value: (rng.next_f64() - 0.5) * 0.3,
            depth: 0,
        }];

        let split_node = |nodes: &mut Vec<TempNode>,
                          node_idx: usize,
                          rng: &mut Xoshiro256PlusPlus|
         -> (usize, usize) {
            let left_idx = nodes.len();
            let right_idx = left_idx + 1;
            let child_depth = nodes[node_idx].depth + 1;
            let feat = ((rng.next_u64() as usize) % n_features) as u32;
            let default_left = (rng.next_u64() & 1) == 0;
            let draw = rng.next_u64() % 16;
            let threshold = match draw {
                0 => f64::INFINITY,
                1 => 0.0,
                2 => -0.0,
                3 => f64::from_bits(1),
                _ => (rng.next_f64() - 0.5) * 4.0,
            };
            nodes[node_idx].is_leaf = false;
            nodes[node_idx].feature = feat;
            nodes[node_idx].threshold = threshold;
            nodes[node_idx].default_left = default_left;
            nodes[node_idx].left = left_idx;
            nodes[node_idx].right = right_idx;
            for _ in 0..2 {
                nodes.push(TempNode {
                    is_leaf: true,
                    feature: 0,
                    threshold: 0.0,
                    default_left: true,
                    left: 0,
                    right: 0,
                    leaf_value: (rng.next_f64() - 0.5) * 0.35,
                    depth: child_depth,
                });
            }
            (left_idx, right_idx)
        };

        // Always grow one spine to exact_depth so tree.max_depth() == exact_depth.
        let mut spine_idx = 0usize;
        let mut side_leaves = Vec::new();
        for _ in 0..exact_depth {
            let (lc, rc) = split_node(&mut temp, spine_idx, rng);
            if (rng.next_u64() & 1) == 0 {
                spine_idx = lc;
                side_leaves.push(rc);
            } else {
                spine_idx = rc;
                side_leaves.push(lc);
            }
        }

        // For non-skewed trees, expand some side branches up to exact_depth (still keeping a mix
        // of short branches and full-depth branches to stress FlatArrayTree short-branch padding).
        if !skewed {
            let extra_splits = (exact_depth * 3).min(24);
            let mut count = 0usize;
            while count < extra_splits && !side_leaves.is_empty() {
                let pos = (rng.next_u64() as usize) % side_leaves.len();
                let cand = side_leaves.swap_remove(pos);
                if temp[cand].depth < exact_depth {
                    let (lc, rc) = split_node(&mut temp, cand, rng);
                    if temp[lc].depth < exact_depth {
                        side_leaves.push(lc);
                        side_leaves.push(rc);
                    }
                    count += 1;
                }
            }
        }

        let mut next_leaf_id = 0u32;
        let nodes: Vec<TreeNode> = temp
            .iter()
            .map(|tn| {
                let d = tn.depth.min(usize::from(u8::MAX)) as u8;
                if tn.is_leaf {
                    let id = next_leaf_id;
                    next_leaf_id += 1;
                    TreeNode::leaf(tn.leaf_value, id, d)
                } else {
                    TreeNode::numerical_split(
                        tn.feature,
                        tn.threshold,
                        tn.left as u32,
                        tn.right as u32,
                        tn.default_left,
                        d,
                    )
                }
            })
            .collect();

        let tree = FlatTree::try_new(n_features, &nodes, None, Vec::new()).unwrap();
        assert_eq!(tree.max_depth(), exact_depth as u32);
        tree
    }

    /// Builds a valid categorical + numerical tree splitting categorically on `cat_feat` (and
    /// numerically on `(cat_feat + 1) % n_features`).
    fn build_categorical_tree(
        rng: &mut Xoshiro256PlusPlus,
        n_features: usize,
        cat_feat: u32,
        default_left: bool,
    ) -> FlatTree {
        let num_feat = ((cat_feat as usize + 1) % n_features) as u32;
        let w0 = (rng.next_u64() | 1u64) & !(1u64 << 63);
        let w1 = (rng.next_u64() & 0xFFFF_FFFF) | 1u64;
        let thresh = (rng.next_f64() - 0.5) * 2.0;
        let v0 = (rng.next_f64() - 0.5) * 0.4;
        let v1 = (rng.next_f64() - 0.5) * 0.4;
        let v2 = (rng.next_f64() - 0.5) * 0.4;
        let nodes = [
            TreeNode::categorical_split(cat_feat, 0, 2, 1, 2, default_left, 0),
            TreeNode::leaf(v0, 0, 1),
            TreeNode::numerical_split(num_feat, thresh, 3, 4, !default_left, 1),
            TreeNode::leaf(v1, 1, 2),
            TreeNode::leaf(v2, 2, 2),
        ];
        FlatTree::try_new(n_features, &nodes, None, vec![w0, w1]).unwrap()
    }

    /// Generates an adversarial feature row-major matrix containing `0.0`, `-0.0`, subnormals,
    /// `NaN`, extremes, and random finite values (no `±inf`).
    fn generate_adversarial_features_f64(
        rng: &mut Xoshiro256PlusPlus,
        n_rows: usize,
        n_cols: usize,
    ) -> Vec<f64> {
        let mut rm = Vec::with_capacity(n_rows * n_cols);
        for _ in 0..(n_rows * n_cols) {
            let val = match rng.next_u64() % 20 {
                0..=7 => 0.0,
                8 => -0.0,
                9 => f64::NAN,
                10 => f64::from_bits(1),
                11 => -f64::from_bits(1),
                12 => 1e-30,
                _ => (rng.next_f64() - 0.5) * 6.0,
            };
            rm.push(val);
        }
        rm
    }

    // M6-T17
    #[test]
    #[allow(unsafe_code)]
    fn m6_t17_flat_array_tree_stump_and_8x_deep_numerical_parity() {
        let mut rng = Xoshiro256PlusPlus::from_seed(0x004D_3654_3137_u64);
        const N_COLS: usize = 8;

        // 1. Direct unit parity of FlatArrayTree<1..=6> (1x, 4x, 8x) vs scalar oracle across
        //    both balanced and skewed short-branch trees, NaN, -0.0, subnormals, and +inf splits.
        let direct_rows_data = generate_adversarial_features_f64(&mut rng, 16, N_COLS);
        let row_slices: Vec<&[f64]> = (0..16)
            .map(|r| &direct_rows_data[r * N_COLS..(r + 1) * N_COLS])
            .collect();
        let mut scratch = ArrayTreeScratch::new();
        for depth in 1..=ARRAY_TREE_MAX_DEPTH {
            for skewed in [false, true] {
                let tree = build_exact_depth_numerical_tree(&mut rng, N_COLS, depth, skewed);
                let nodes = tree.nodes();
                scratch.load_from_flat_tree(nodes, depth);

                let expected: Vec<f64> = row_slices
                    .iter()
                    .map(|&r| eval_tree_numerical_1::<NUM_CMP_LE, _>(nodes, r))
                    .collect();

                for (r_idx, &row) in row_slices.iter().enumerate() {
                    let got1 = match depth {
                        // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                        1 => unsafe {
                            eval_array_tree_1_const::<1, ARRAY_MODE_LE_MIXED_DEF, _>(
                                &scratch.tree,
                                row,
                            )
                        },
                        // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                        2 => unsafe {
                            eval_array_tree_1_const::<2, ARRAY_MODE_LE_MIXED_DEF, _>(
                                &scratch.tree,
                                row,
                            )
                        },
                        // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                        3 => unsafe {
                            eval_array_tree_1_const::<3, ARRAY_MODE_LE_MIXED_DEF, _>(
                                &scratch.tree,
                                row,
                            )
                        },
                        // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                        4 => unsafe {
                            eval_array_tree_1_const::<4, ARRAY_MODE_LE_MIXED_DEF, _>(
                                &scratch.tree,
                                row,
                            )
                        },
                        // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                        5 => unsafe {
                            eval_array_tree_1_const::<5, ARRAY_MODE_LE_MIXED_DEF, _>(
                                &scratch.tree,
                                row,
                            )
                        },
                        // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                        _ => unsafe {
                            eval_array_tree_1_const::<6, ARRAY_MODE_LE_MIXED_DEF, _>(
                                &scratch.tree,
                                row,
                            )
                        },
                    };
                    assert_eq!(
                        got1.to_bits(),
                        expected[r_idx].to_bits(),
                        "FlatArrayTree 1x mismatch depth={depth} skewed={skewed} row={r_idx}"
                    );
                }

                let rows4 = [row_slices[0], row_slices[1], row_slices[2], row_slices[3]];
                let got4 = match depth {
                    // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                    1 => unsafe {
                        eval_array_tree_4_const::<1, ARRAY_MODE_LE_MIXED_DEF, _>(
                            &scratch.tree,
                            rows4,
                        )
                    },
                    // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                    2 => unsafe {
                        eval_array_tree_4_const::<2, ARRAY_MODE_LE_MIXED_DEF, _>(
                            &scratch.tree,
                            rows4,
                        )
                    },
                    // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                    3 => unsafe {
                        eval_array_tree_4_const::<3, ARRAY_MODE_LE_MIXED_DEF, _>(
                            &scratch.tree,
                            rows4,
                        )
                    },
                    // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                    4 => unsafe {
                        eval_array_tree_4_const::<4, ARRAY_MODE_LE_MIXED_DEF, _>(
                            &scratch.tree,
                            rows4,
                        )
                    },
                    // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                    5 => unsafe {
                        eval_array_tree_4_const::<5, ARRAY_MODE_LE_MIXED_DEF, _>(
                            &scratch.tree,
                            rows4,
                        )
                    },
                    // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                    _ => unsafe {
                        eval_array_tree_4_const::<6, ARRAY_MODE_LE_MIXED_DEF, _>(
                            &scratch.tree,
                            rows4,
                        )
                    },
                };
                for k in 0..4 {
                    assert_eq!(got4[k].to_bits(), expected[k].to_bits());
                }

                let rows8 = [
                    row_slices[0],
                    row_slices[1],
                    row_slices[2],
                    row_slices[3],
                    row_slices[4],
                    row_slices[5],
                    row_slices[6],
                    row_slices[7],
                ];
                let got8 = match depth {
                    // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                    1 => unsafe {
                        eval_array_tree_8_const::<1, ARRAY_MODE_LE_MIXED_DEF, _>(
                            &scratch.tree,
                            rows8,
                        )
                    },
                    // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                    2 => unsafe {
                        eval_array_tree_8_const::<2, ARRAY_MODE_LE_MIXED_DEF, _>(
                            &scratch.tree,
                            rows8,
                        )
                    },
                    // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                    3 => unsafe {
                        eval_array_tree_8_const::<3, ARRAY_MODE_LE_MIXED_DEF, _>(
                            &scratch.tree,
                            rows8,
                        )
                    },
                    // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                    4 => unsafe {
                        eval_array_tree_8_const::<4, ARRAY_MODE_LE_MIXED_DEF, _>(
                            &scratch.tree,
                            rows8,
                        )
                    },
                    // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                    5 => unsafe {
                        eval_array_tree_8_const::<5, ARRAY_MODE_LE_MIXED_DEF, _>(
                            &scratch.tree,
                            rows8,
                        )
                    },
                    // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                    _ => unsafe {
                        eval_array_tree_8_const::<6, ARRAY_MODE_LE_MIXED_DEF, _>(
                            &scratch.tree,
                            rows8,
                        )
                    },
                };
                for k in 0..8 {
                    assert_eq!(got8[k].to_bits(), expected[k].to_bits());
                }
            }
        }

        // 2. Direct unit parity of eval_tree_numerical_8 and eval_tree_numerical_4 on depths 0..=12.
        for depth in 0..=12 {
            for skewed in [false, true] {
                let tree = build_exact_depth_numerical_tree(&mut rng, N_COLS, depth, skewed);
                let nodes = tree.nodes();
                let expected: Vec<f64> = row_slices[..8]
                    .iter()
                    .map(|&r| eval_tree_numerical_1::<NUM_CMP_LE, _>(nodes, r))
                    .collect();
                // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                let got8 = unsafe {
                    eval_tree_numerical_8::<NUM_CMP_LE, _>(
                        nodes,
                        [
                            row_slices[0],
                            row_slices[1],
                            row_slices[2],
                            row_slices[3],
                            row_slices[4],
                            row_slices[5],
                            row_slices[6],
                            row_slices[7],
                        ],
                    )
                };
                // SAFETY: `tree` is validated with `n_features == N_COLS == row.len()`.
                let got4 = unsafe {
                    eval_tree_numerical_4::<NUM_CMP_LE, _>(
                        nodes,
                        [row_slices[0], row_slices[1], row_slices[2], row_slices[3]],
                    )
                };
                for k in 0..8 {
                    assert_eq!(
                        got8[k].to_bits(),
                        expected[k].to_bits(),
                        "eval_tree_numerical_8 mismatch depth={depth} skewed={skewed} k={k}"
                    );
                }
                for k in 0..4 {
                    assert_eq!(got4[k].to_bits(), expected[k].to_bits());
                }
            }
        }

        // 3. Build ensemble containing EVERY max_depth in 0..=12 (stumps, FlatArrayTree 1..=6,
        //    and deep 7..=12 trees).
        #[cfg(miri)]
        let depths: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7, 10];
        #[cfg(not(miri))]
        let depths: &[usize] = &[
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0,
            6, 8, 10, 3, 5, 1, 4, 2, 6, 7, 9, 12,
        ];
        let trees: Vec<FlatTree> = depths
            .iter()
            .enumerate()
            .map(|(idx, &d)| build_exact_depth_numerical_tree(&mut rng, N_COLS, d, idx % 2 == 1))
            .collect();

        let pool1 = ThreadPool::new(1).unwrap();
        let pool_mt = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();

        // Verify 0-row public view rejection and 0-row internal tile zero-panic invariants.
        let ens_id =
            TreeEnsemble::try_new(N_COLS, vec![-0.25], PostTransform::Identity, trees.clone())
                .unwrap();
        assert!(RowMajorView::<f64>::try_new(&[], 0, N_COLS).is_err());
        let empty_src = RowMajorSource::<f64> {
            data: &[],
            n_rows: 0,
            n_cols: N_COLS,
        };
        let mut empty_out: [f64; 0] = [];
        ens_id
            .eval_validated_matrix_into(
                &empty_src,
                false,
                &mut empty_out,
                Some(&pool1),
                "zero_rows",
            )
            .unwrap();
        eval_tile_scalar_numerical(
            ens_id.flat_trees().unwrap(),
            -0.25,
            PostTransform::Identity,
            false,
            &empty_src,
            0,
            &mut empty_out,
            &mut scratch,
            PredictSimdMode::detect(),
        );
        eval_tile_multi_numerical(
            ens_id.flat_trees().unwrap(),
            &[0.1, 0.2, 0.3],
            PostTransform::Softmax,
            false,
            &empty_src,
            0,
            &mut empty_out,
            &mut scratch,
            PredictSimdMode::detect(),
        );
        let empty_err = AtomicUsize::new(usize::MAX);
        eval_tile_categorical(
            ens_id.flat_trees().unwrap(),
            &[0.1],
            PostTransform::Identity,
            false,
            &empty_src,
            0,
            0,
            &mut empty_out,
            &empty_err,
            &mut scratch,
            PredictSimdMode::detect(),
        );
        assert_eq!(empty_err.load(Ordering::Relaxed), usize::MAX);

        // 4. Unaligned row-count differential sweep across RowMajor/ColMajor/Csr (f32 & f64),
        //    all PostTransforms, 1T & 4T, checking 0-ULP single == 1T == NT parity.
        #[cfg(miri)]
        let row_counts: &[usize] = &[1, 4, 9, 16, 33];
        #[cfg(not(miri))]
        let row_counts: &[usize] = &[1, 3, 4, 7, 8, 9, 15, 16, 17, 63, 64, 65, 131, 259];

        let max_rows = *row_counts.last().unwrap();
        let master_rm_f64 = generate_adversarial_features_f64(&mut rng, max_rows, N_COLS);
        let master_rm_f32: Vec<f32> = master_rm_f64.iter().map(|&v| v as f32).collect();

        // Scalar Identity, Sigmoid, Exp + Multi-output (K=3) Softmax.
        let ens_sig =
            TreeEnsemble::try_new(N_COLS, vec![0.125], PostTransform::Sigmoid, trees.clone())
                .unwrap();
        #[cfg(not(miri))]
        let ens_exp =
            TreeEnsemble::try_new(N_COLS, vec![-0.4], PostTransform::Exp, trees.clone()).unwrap();
        let ens_soft = TreeEnsemble::try_new(
            N_COLS,
            vec![0.1, -0.2, 0.3],
            PostTransform::Softmax,
            trees.clone(),
        )
        .unwrap();

        #[cfg(miri)]
        let ensembles: [(&TreeEnsemble, bool, bool); 2] =
            [(&ens_id, true, false), (&ens_soft, false, true)];
        #[cfg(miri)]
        let _ = &ens_sig;
        #[cfg(not(miri))]
        let ensembles: [(&TreeEnsemble, bool, bool); 6] = [
            (&ens_id, true, false),
            (&ens_id, false, false),
            (&ens_sig, false, true),
            (&ens_exp, false, true),
            (&ens_soft, true, false),
            (&ens_soft, false, true),
        ];

        for (ens, raw_margin, uses_exp) in ensembles {
            let num_outputs = ens.num_outputs();
            let mut single_ref_f64 = vec![0.0_f64; max_rows * num_outputs];
            let mut single_ref_f32 = vec![0.0_f64; max_rows * num_outputs];
            for r in 0..max_rows {
                let out64 = &mut single_ref_f64[r * num_outputs..(r + 1) * num_outputs];
                let out32 = &mut single_ref_f32[r * num_outputs..(r + 1) * num_outputs];
                let r64 = &master_rm_f64[r * N_COLS..(r + 1) * N_COLS];
                let r32 = &master_rm_f32[r * N_COLS..(r + 1) * N_COLS];
                if raw_margin {
                    ens.predict_row_raw_f64_into(r64, out64).unwrap();
                    ens.predict_row_raw_f32_into(r32, out32).unwrap();
                } else {
                    ens.predict_row_f64_into(r64, out64).unwrap();
                    ens.predict_row_f32_into(r32, out32).unwrap();
                }
            }

            for &n_rows in row_counts {
                let rm64 = &master_rm_f64[..n_rows * N_COLS];
                let rm32 = &master_rm_f32[..n_rows * N_COLS];
                #[cfg(not(miri))]
                let cm64 = dense_to_col_major(rm64, n_rows, N_COLS);
                let cm32 = dense_to_col_major(rm32, n_rows, N_COLS);
                let (ip64, idx64, val64) = dense_to_csr(rm64, n_rows, N_COLS);
                #[cfg(not(miri))]
                let (ip32, idx32, val32) = dense_to_csr(rm32, n_rows, N_COLS);

                let exp64 = &single_ref_f64[..n_rows * num_outputs];
                let exp32 = &single_ref_f32[..n_rows * num_outputs];

                for pool in [&pool1, &pool_mt] {
                    #[cfg(miri)]
                    let blocks: [(RowBlockView<'_>, &[f64], &str); 3] = [
                        (
                            RowBlockView::from(
                                RowMajorView::try_new(rm64, n_rows, N_COLS).unwrap(),
                            ),
                            exp64,
                            "rm64",
                        ),
                        (
                            RowBlockView::from(
                                ColMajorView::try_new(&cm32, n_rows, N_COLS).unwrap(),
                            ),
                            exp32,
                            "cm32",
                        ),
                        (
                            RowBlockView::from(
                                CsrView::try_new(n_rows, N_COLS, &ip64, &idx64, &val64).unwrap(),
                            ),
                            exp64,
                            "csr64",
                        ),
                    ];
                    #[cfg(not(miri))]
                    let blocks: [(RowBlockView<'_>, &[f64], &str); 6] = [
                        (
                            RowBlockView::from(
                                RowMajorView::try_new(rm64, n_rows, N_COLS).unwrap(),
                            ),
                            exp64,
                            "rm64",
                        ),
                        (
                            RowBlockView::from(
                                RowMajorView::try_new(rm32, n_rows, N_COLS).unwrap(),
                            ),
                            exp32,
                            "rm32",
                        ),
                        (
                            RowBlockView::from(
                                ColMajorView::try_new(&cm64, n_rows, N_COLS).unwrap(),
                            ),
                            exp64,
                            "cm64",
                        ),
                        (
                            RowBlockView::from(
                                ColMajorView::try_new(&cm32, n_rows, N_COLS).unwrap(),
                            ),
                            exp32,
                            "cm32",
                        ),
                        (
                            RowBlockView::from(
                                CsrView::try_new(n_rows, N_COLS, &ip64, &idx64, &val64).unwrap(),
                            ),
                            exp64,
                            "csr64",
                        ),
                        (
                            RowBlockView::from(
                                CsrView::try_new(n_rows, N_COLS, &ip32, &idx32, &val32).unwrap(),
                            ),
                            exp32,
                            "csr32",
                        ),
                    ];

                    let mut out = vec![0.0_f64; n_rows * num_outputs];
                    for (block, expected, tag) in blocks {
                        out.fill(f64::NAN);
                        ens.predict_block_into(block, raw_margin, &mut out, pool)
                            .unwrap();
                        for (i, (&g, &e)) in out.iter().zip(expected).enumerate() {
                            assert_pred_match(
                                g,
                                e,
                                uses_exp,
                                &format!(
                                    "M6-T17 {tag} n_rows={n_rows} k={num_outputs} raw={raw_margin} t={} idx={i}",
                                    pool.num_threads()
                                ),
                            );
                        }
                    }
                }
            }
        }
    }

    // M6-T18
    #[test]
    fn m6_t18_col_major_stack_transpose_wide_direct_and_mixed_categorical_parity() {
        let mut rng = Xoshiro256PlusPlus::from_seed(0x004D_3654_3138_u64);
        let pool1 = ThreadPool::new(1).unwrap();
        let pool_mt = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();

        // 1. ColMajor stack transpose (n_cols <= COL_MAJOR_TILE_MAX_COLS, testing odd-stride
        //    multiples of 8 and exact boundary) vs wide direct ColMajor (n_cols > max), both
        //    contiguous and row-sliced strided, f32 & f64, scalar & multi-output.
        #[cfg(miri)]
        let col_widths: &[usize] = &[1, 8, 16, 17];
        #[cfg(not(miri))]
        let col_widths: &[usize] = &[1, 3, 4, 7, 8, 20, 64, 65, 80];
        #[cfg(miri)]
        const CM_N_ROWS: usize = 21;
        #[cfg(not(miri))]
        const CM_N_ROWS: usize = 131;

        for &n_cols in col_widths {
            let trees = vec![
                build_exact_depth_numerical_tree(&mut rng, n_cols, 0, false),
                build_exact_depth_numerical_tree(&mut rng, n_cols, 3, true),
                build_exact_depth_numerical_tree(&mut rng, n_cols, 6, false),
                build_exact_depth_numerical_tree(&mut rng, n_cols, 8, true),
                build_exact_depth_numerical_tree(&mut rng, n_cols, 1, false),
                build_exact_depth_numerical_tree(&mut rng, n_cols, 5, true),
            ];
            let ens_scalar =
                TreeEnsemble::try_new(n_cols, vec![0.25], PostTransform::Identity, trees.clone())
                    .unwrap();
            let ens_multi =
                TreeEnsemble::try_new(n_cols, vec![-0.1, 0.2, 0.3], PostTransform::Softmax, trees)
                    .unwrap();

            let rm64 = generate_adversarial_features_f64(&mut rng, CM_N_ROWS, n_cols);
            let rm32: Vec<f32> = rm64.iter().map(|&v| v as f32).collect();
            let cm64 = dense_to_col_major(&rm64, CM_N_ROWS, n_cols);
            let cm32 = dense_to_col_major(&rm32, CM_N_ROWS, n_cols);
            let v_cm64 = ColMajorView::try_new(&cm64, CM_N_ROWS, n_cols).unwrap();
            let v_cm32 = ColMajorView::try_new(&cm32, CM_N_ROWS, n_cols).unwrap();

            let ref64_s: Vec<f64> = (0..CM_N_ROWS)
                .map(|r| {
                    ens_scalar
                        .predict_row_f64(&rm64[r * n_cols..(r + 1) * n_cols])
                        .unwrap()
                })
                .collect();
            let ref32_s: Vec<f64> = (0..CM_N_ROWS)
                .map(|r| {
                    ens_scalar
                        .predict_row_f32(&rm32[r * n_cols..(r + 1) * n_cols])
                        .unwrap()
                })
                .collect();

            let mut ref64_m = vec![0.0_f64; CM_N_ROWS * 3];
            for r in 0..CM_N_ROWS {
                ens_multi
                    .predict_row_raw_f64_into(
                        &rm64[r * n_cols..(r + 1) * n_cols],
                        &mut ref64_m[r * 3..(r + 1) * 3],
                    )
                    .unwrap();
            }

            let sub_range = 3..(CM_N_ROWS - 2);
            for pool in [&pool1, &pool_mt] {
                let got64 = ens_scalar
                    .predict_block(v_cm64.into(), false, pool)
                    .unwrap();
                let got32 = ens_scalar
                    .predict_block(v_cm32.into(), false, pool)
                    .unwrap();
                for (r, (&g, &e)) in got64.iter().zip(&ref64_s).enumerate() {
                    assert_eq!(g.to_bits(), e.to_bits(), "cm64 n_cols={n_cols} row={r}");
                }
                for (r, (&g, &e)) in got32.iter().zip(&ref32_s).enumerate() {
                    assert_eq!(g.to_bits(), e.to_bits(), "cm32 n_cols={n_cols} row={r}");
                }

                // Strided ColMajorView (f64 & f32) + multi-output raw margin.
                let got64_sub = ens_scalar
                    .predict_block(
                        v_cm64.slice_rows(sub_range.clone()).unwrap().into(),
                        false,
                        pool,
                    )
                    .unwrap();
                let got32_sub = ens_scalar
                    .predict_block(
                        v_cm32.slice_rows(sub_range.clone()).unwrap().into(),
                        false,
                        pool,
                    )
                    .unwrap();
                for (i, (&g, &e)) in got64_sub
                    .iter()
                    .zip(&ref64_s[sub_range.clone()])
                    .enumerate()
                {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "strided cm64 n_cols={n_cols} i={i}"
                    );
                }
                for (i, (&g, &e)) in got32_sub
                    .iter()
                    .zip(&ref32_s[sub_range.clone()])
                    .enumerate()
                {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "strided cm32 n_cols={n_cols} i={i}"
                    );
                }

                let got_m = ens_multi.predict_block(v_cm64.into(), true, pool).unwrap();
                for (i, (&g, &e)) in got_m.iter().zip(&ref64_m).enumerate() {
                    assert_eq!(g.to_bits(), e.to_bits(), "multi cm64 n_cols={n_cols} i={i}");
                }
            }
        }

        // 2. Mixed numerical + categorical ensembles (both scalar and multi-output K=3),
        //    testing both transposed (n_cols <= max) and direct wide (n_cols > max) ColMajor,
        //    plus RowMajor and CSR, AND earliest-row fractional-categorical error determinism
        //    when a later row fails in an earlier tree and an earlier row fails in a later tree!
        #[cfg(miri)]
        let mixed_col_widths: &[usize] = &[6, 17];
        #[cfg(not(miri))]
        let mixed_col_widths: &[usize] = &[8, 70];
        #[cfg(miri)]
        const MIX_N_ROWS: usize = 21;
        #[cfg(not(miri))]
        const MIX_N_ROWS: usize = 131;

        for &n_cols in mixed_col_widths {
            // Interleave stumps, FlatArrayTree (depth 1..=6), deep numerical (depth 8), and
            // two categorical trees splitting on features 0 and 2.
            let mixed_trees = vec![
                build_exact_depth_numerical_tree(&mut rng, n_cols, 0, false),
                build_exact_depth_numerical_tree(&mut rng, n_cols, 4, true),
                build_categorical_tree(&mut rng, n_cols, 0, false), // tree 2: cat feat 0
                build_exact_depth_numerical_tree(&mut rng, n_cols, 6, false),
                build_exact_depth_numerical_tree(&mut rng, n_cols, 8, true),
                build_exact_depth_numerical_tree(&mut rng, n_cols, 2, false),
                build_exact_depth_numerical_tree(&mut rng, n_cols, 5, true),
                build_exact_depth_numerical_tree(&mut rng, n_cols, 0, false),
                build_exact_depth_numerical_tree(&mut rng, n_cols, 7, false),
                build_categorical_tree(&mut rng, n_cols, 2, true), // tree 9: cat feat 2
                build_exact_depth_numerical_tree(&mut rng, n_cols, 3, false),
                build_exact_depth_numerical_tree(&mut rng, n_cols, 6, true),
            ];
            let ens_mix_s = TreeEnsemble::try_new(
                n_cols,
                vec![-0.15],
                PostTransform::Sigmoid,
                mixed_trees.clone(),
            )
            .unwrap();
            let ens_mix_m = TreeEnsemble::try_new(
                n_cols,
                vec![0.2, -0.3, 0.1],
                PostTransform::Softmax,
                mixed_trees,
            )
            .unwrap();

            // Build valid feature matrix where categorical columns 0 and 2 hold valid integers
            // (including -0.0, 0.0, 64.0, 127.0, OOB 200.0, negative -2.0, and NaN).
            let mut rm64 = generate_adversarial_features_f64(&mut rng, MIX_N_ROWS, n_cols);
            let cat_pool = [-2.0, -0.0, 0.0, 1.0, 5.0, 63.0, 64.0, 95.0, 200.0, f64::NAN];
            for r in 0..MIX_N_ROWS {
                rm64[r * n_cols] = cat_pool[(rng.next_u64() as usize) % cat_pool.len()];
                rm64[r * n_cols + 2] = cat_pool[(rng.next_u64() as usize) % cat_pool.len()];
            }
            let rm32: Vec<f32> = rm64.iter().map(|&v| v as f32).collect();
            let cm64 = dense_to_col_major(&rm64, MIX_N_ROWS, n_cols);
            let cm32 = dense_to_col_major(&rm32, MIX_N_ROWS, n_cols);
            let (ip64, idx64, val64) = dense_to_csr(&rm64, MIX_N_ROWS, n_cols);

            let ref64_s_raw: Vec<f64> = (0..MIX_N_ROWS)
                .map(|r| {
                    ens_mix_s
                        .predict_row_raw_f64(&rm64[r * n_cols..(r + 1) * n_cols])
                        .unwrap()
                })
                .collect();
            let ref64_s_prob: Vec<f64> = (0..MIX_N_ROWS)
                .map(|r| {
                    ens_mix_s
                        .predict_row_f64(&rm64[r * n_cols..(r + 1) * n_cols])
                        .unwrap()
                })
                .collect();
            let ref32_s_raw: Vec<f64> = (0..MIX_N_ROWS)
                .map(|r| {
                    ens_mix_s
                        .predict_row_raw_f32(&rm32[r * n_cols..(r + 1) * n_cols])
                        .unwrap()
                })
                .collect();
            let mut ref64_m_prob = vec![0.0_f64; MIX_N_ROWS * 3];
            for r in 0..MIX_N_ROWS {
                ens_mix_m
                    .predict_row_f64_into(
                        &rm64[r * n_cols..(r + 1) * n_cols],
                        &mut ref64_m_prob[r * 3..(r + 1) * 3],
                    )
                    .unwrap();
            }

            let v_rm64 = RowMajorView::try_new(&rm64, MIX_N_ROWS, n_cols).unwrap();
            let v_cm64 = ColMajorView::try_new(&cm64, MIX_N_ROWS, n_cols).unwrap();
            let v_cm32 = ColMajorView::try_new(&cm32, MIX_N_ROWS, n_cols).unwrap();
            let v_csr64 = CsrView::try_new(MIX_N_ROWS, n_cols, &ip64, &idx64, &val64).unwrap();

            for pool in [&pool1, &pool_mt] {
                for (block, tag) in [
                    (RowBlockView::from(v_rm64), "rm64"),
                    (RowBlockView::from(v_cm64), "cm64"),
                    (RowBlockView::from(v_csr64), "csr64"),
                ] {
                    let got_raw = ens_mix_s.predict_block(block, true, pool).unwrap();
                    let got_prob = ens_mix_s.predict_block(block, false, pool).unwrap();
                    let got_m = ens_mix_m.predict_block(block, false, pool).unwrap();
                    for (r, (&g, &e)) in got_raw.iter().zip(&ref64_s_raw).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            e.to_bits(),
                            "mix raw {tag} n_cols={n_cols} r={r}"
                        );
                    }
                    for (r, (&g, &e)) in got_prob.iter().zip(&ref64_s_prob).enumerate() {
                        assert_pred_match(
                            g,
                            e,
                            true,
                            &format!("mix prob {tag} n_cols={n_cols} r={r}"),
                        );
                    }
                    for (i, (&g, &e)) in got_m.iter().zip(&ref64_m_prob).enumerate() {
                        assert_pred_match(
                            g,
                            e,
                            true,
                            &format!("mix multi {tag} n_cols={n_cols} i={i}"),
                        );
                    }
                }
                let got_cm32 = ens_mix_s.predict_block(v_cm32.into(), true, pool).unwrap();
                for (r, (&g, &e)) in got_cm32.iter().zip(&ref32_s_raw).enumerate() {
                    assert_eq!(g.to_bits(), e.to_bits(), "mix cm32 n_cols={n_cols} r={r}");
                }
            }

            // Adversarial cross-tree earliest-row categorical error:
            // - Row `later_row` fails EARLIER in tree 2 (cat feat 0 = 1.5).
            // - Row `earlier_row` succeeds in tree 2, then fails LATER in tree 9 (cat feat 2 = 2.75).
            // Both reside in the SAME row tile on 1T and may span tiles/threads on MT; every layout
            // and thread count MUST report `earlier_row` (cat feature 2, value 2.75)!
            let earlier_row = 5usize;
            let later_row = 12usize;
            let mut bad_rm = rm64.clone();
            bad_rm[later_row * n_cols] = 1.5;
            bad_rm[earlier_row * n_cols + 2] = 2.75;
            let bad_cm = dense_to_col_major(&bad_rm, MIX_N_ROWS, n_cols);
            let (bip, bidx, bval) = dense_to_csr(&bad_rm, MIX_N_ROWS, n_cols);

            let bv_rm = RowMajorView::try_new(&bad_rm, MIX_N_ROWS, n_cols).unwrap();
            let bv_cm = ColMajorView::try_new(&bad_cm, MIX_N_ROWS, n_cols).unwrap();
            let bv_csr = CsrView::try_new(MIX_N_ROWS, n_cols, &bip, &bidx, &bval).unwrap();

            let expected_err = ens_mix_s
                .predict_block(bv_rm.into(), false, &pool1)
                .unwrap_err();
            assert!(
                matches!(
                    expected_err,
                    ArborError::InvalidData { ref reason, .. }
                        if reason.contains(&format!("row {earlier_row}"))
                            && reason.contains("feature 2")
                ),
                "expected earliest categorical error at row {earlier_row} feature 2, got {expected_err:?}"
            );

            for pool in [&pool1, &pool_mt] {
                for block in [
                    RowBlockView::from(bv_rm),
                    RowBlockView::from(bv_cm),
                    RowBlockView::from(bv_csr),
                ] {
                    let err = ens_mix_s.predict_block(block, false, pool).unwrap_err();
                    assert_eq!(err, expected_err);
                }
            }

            // Earliest-cell ±inf rejection on ColMajor (both transposed and wide direct, contiguous
            // & strided, f32 & f64) leaving `out` untouched.
            let mut inf_rm64 = rm64.clone();
            let inf_early_row = 7usize;
            let inf_early_col = 1usize;
            inf_rm64[inf_early_row * n_cols + inf_early_col] = f64::INFINITY;
            inf_rm64[inf_early_row * n_cols + (n_cols - 1)] = f64::NEG_INFINITY;
            inf_rm64[(MIX_N_ROWS - 1) * n_cols] = f64::NEG_INFINITY;
            let inf_rm32: Vec<f32> = inf_rm64.iter().map(|&v| v as f32).collect();
            let inf_cm64 = dense_to_col_major(&inf_rm64, MIX_N_ROWS, n_cols);
            let inf_cm32 = dense_to_col_major(&inf_rm32, MIX_N_ROWS, n_cols);
            let iv_cm64 = ColMajorView::try_new(&inf_cm64, MIX_N_ROWS, n_cols).unwrap();
            let iv_cm32 = ColMajorView::try_new(&inf_cm32, MIX_N_ROWS, n_cols).unwrap();
            let expected_inf_idx = inf_early_row * n_cols + inf_early_col;

            for pool in [&pool1, &pool_mt] {
                for block in [RowBlockView::from(iv_cm64), RowBlockView::from(iv_cm32)] {
                    let mut out = vec![77.0_f64; MIX_N_ROWS];
                    let err = ens_mix_s
                        .predict_block_into(block, false, &mut out, pool)
                        .unwrap_err();
                    assert!(matches!(
                        err,
                        ArborError::InvalidFloat { index, value, .. }
                            if index == expected_inf_idx && value == f64::INFINITY
                    ));
                    assert!(out.iter().all(|&x| x == 77.0_f64));
                }

                // Strided ColMajor slice starting at row 2.
                let slice_start = 2usize;
                let expected_sliced_inf = (inf_early_row - slice_start) * n_cols + inf_early_col;
                let mut out_sub = vec![88.0_f64; MIX_N_ROWS - slice_start];
                let err_sub = ens_mix_s
                    .predict_block_into(
                        iv_cm64.slice_rows(slice_start..MIX_N_ROWS).unwrap().into(),
                        false,
                        &mut out_sub,
                        pool,
                    )
                    .unwrap_err();
                assert!(matches!(
                    err_sub,
                    ArborError::InvalidFloat { index, value, .. }
                        if index == expected_sliced_inf && value == f64::INFINITY
                ));
                assert!(out_sub.iter().all(|&x| x == 88.0_f64));
            }
        }
    }

    // M6-T19: End-to-end TreeEnsemble::predict_* on extended routing flags
    // (FLAG_STRICT_LT, FLAG_ZERO_AS_MISSING, FLAG_CAT_RIGHT_BITSET) across single-row,
    // 1T/4T batch, RowMajor, ColMajor (transposed & direct, contiguous & strided), and CSR,
    // including imported LightGBM .txt and XGBoost .json ensembles (0-ULP parity).
    #[test]
    fn m6_t19_extended_routing_flags_and_imported_codecs_zero_ulp() {
        // 1. Direct extended-flag tree truth tables on FlatTree + TreeEnsemble:
        //    - f0: strict `< 1.0` (FLAG_STRICT_LT), default_left = false
        //    - f1: zero-as-missing (`|x| <= LGB_ZERO_AS_MISSING_THRESHOLD`, FLAG_ZERO_AS_MISSING),
        //          threshold = -10.0, default_left = true (so 0.0 / 1e-35f route LEFT despite 0.0 > -10.0!)
        //    - f2: XGBoost right-going categorical bitset R = {1, 3} (FLAG_CAT_RIGHT_BITSET),
        //          default_left = false (so NaN -> RIGHT, while -1 / 0 / 2 / 9999 -> LEFT!)
        let t_strict = FlatTree::try_new(
            4,
            &[
                TreeNode::numerical_split_with_flags(0, 1.0, 1, 2, false, true, false, 0),
                TreeNode::leaf(-2.0, 0, 1),
                TreeNode::leaf(2.0, 1, 1),
            ],
            None,
            Vec::new(),
        )
        .unwrap();
        assert!(t_strict.has_extended_routing());
        assert!(!t_strict.has_categorical_splits());
        // Strict `<`: 1.0.next_down() -> left (-2.0), exact 1.0 -> right (+2.0), NaN -> right (+2.0).
        assert_eq!(
            t_strict
                .predict_row_f64(&[1.0_f64.next_down(), 0.0, 0.0, 0.0])
                .unwrap(),
            -2.0
        );
        assert_eq!(
            t_strict.predict_row_f64(&[1.0, 0.0, 0.0, 0.0]).unwrap(),
            2.0
        );
        assert_eq!(
            t_strict
                .predict_row_f64(&[f64::NAN, 0.0, 0.0, 0.0])
                .unwrap(),
            2.0
        );

        let t_zero_miss = FlatTree::try_new(
            4,
            &[
                TreeNode::numerical_split_with_flags(1, -10.0, 1, 2, true, false, true, 0),
                TreeNode::leaf(-5.0, 0, 1),
                TreeNode::leaf(5.0, 1, 1),
            ],
            None,
            Vec::new(),
        )
        .unwrap();
        assert!(t_zero_miss.has_extended_routing());
        let z_thr = LGB_ZERO_AS_MISSING_THRESHOLD;
        // Zero-as-missing: 0.0, -0.0, ±z_thr, NaN all route via default_left=true -> -5.0;
        // z_thr.next_up() is non-missing and > -10.0 -> right (+5.0).
        for v in [0.0, -0.0, z_thr, -z_thr, f64::NAN, -10.0] {
            assert_eq!(
                t_zero_miss.predict_row_f64(&[0.0, v, 0.0, 0.0]).unwrap(),
                -5.0,
                "zero-as-missing expected LEFT for v={v:e}"
            );
        }
        assert_eq!(
            t_zero_miss
                .predict_row_f64(&[0.0, z_thr.next_up(), 0.0, 0.0])
                .unwrap(),
            5.0
        );
        assert_eq!(
            t_zero_miss
                .predict_row_f64(&[0.0, -z_thr.next_up(), 0.0, 0.0])
                .unwrap(),
            5.0
        );

        let t_cat_right = FlatTree::try_new(
            4,
            &[
                TreeNode::categorical_split_right_bitset(2, 0, 1, 1, 2, false, 0),
                TreeNode::leaf(-3.0, 0, 1),
                TreeNode::leaf(3.0, 1, 1),
            ],
            None,
            vec![(1u64 << 1) | (1u64 << 3)],
        )
        .unwrap();
        assert!(t_cat_right.has_extended_routing());
        assert!(t_cat_right.has_categorical_splits());
        // Categories in R={1,3} and NaN (default_left=false) -> right (+3.0);
        // non-NaN integers outside R (0, -0.0, 2, -1, 9999, 1e12) -> left (-3.0).
        for v in [1.0, 3.0, f64::NAN] {
            assert_eq!(
                t_cat_right.predict_row_f64(&[0.0, 0.0, v, 0.0]).unwrap(),
                3.0,
                "cat right-bitset expected RIGHT for v={v:?}"
            );
        }
        for v in [0.0, -0.0, 2.0, -1.0, 9999.0, 1e12] {
            assert_eq!(
                t_cat_right.predict_row_f64(&[0.0, 0.0, v, 0.0]).unwrap(),
                -3.0,
                "cat right-bitset expected LEFT for v={v:?}"
            );
        }
        assert!(matches!(
            t_cat_right.predict_row_f64(&[0.0, 0.0, 1.5, 0.0]),
            Err(ArborError::InvalidData { .. })
        ));

        // 2. Imported LightGBM .txt (MissingType::Zero + categorical) AND imported XGBoost .json
        //    (strict `<`, inverted categorical bitset, binary:logistic ProbToMargin).
        let lgb_txt = "\
tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=3
objective=binary sigmoid:1
feature_names=f0 f1 f2 f3
feature_infos=none none none none

Tree=0
num_leaves=3
num_cat=1
split_feature=1 2
split_gain=10.0 5.0
threshold=-10.0 0
decision_type=6 1
left_child=1 -1
right_child=-2 -3
leaf_value=-0.75 0.5 1.25
cat_boundaries=0 1
cat_threshold=10
shrinkage=1

end of trees
";
        // decision_type=6 = 0b0110 -> default_left=true, MissingType::Zero (1 << 2).
        // decision_type=1 = 0b0001 -> categorical, cat_threshold=10 (0b1010 -> cats {1, 3} go left).
        let lgb_ens = TreeEnsemble::from_lightgbm_text(lgb_txt).unwrap();
        assert!(lgb_ens.has_extended_routing());
        assert!(lgb_ens.has_categorical_splits());

        let xgb_json = r#"{
            "version": [3, 5, 0],
            "learner": {
                "learner_model_param": {
                    "base_score": "[5E-1]",
                    "num_class": "0",
                    "num_feature": "4",
                    "num_target": "1"
                },
                "objective": { "name": "binary:logistic" },
                "gradient_booster": {
                    "name": "gbtree",
                    "model": {
                        "gbtree_model_param": { "num_parallel_tree": "1", "num_trees": "2" },
                        "tree_info": [0, 0],
                        "trees": [
                            {
                                "tree_param": { "num_nodes": "3", "num_deleted": "0", "size_leaf_vector": "0", "num_feature": "4" },
                                "left_children": [1, -1, -1],
                                "right_children": [2, -1, -1],
                                "parents": [2147483647, 0, 0],
                                "split_indices": [0, 0, 0],
                                "split_conditions": [1.0, -0.6, 0.8],
                                "default_left": [0, 0, 0],
                                "split_type": [0, 0, 0],
                                "base_weights": [0.0, -6.0, 8.0],
                                "sum_hessian": [10.0, 5.0, 5.0],
                                "loss_changes": [1.0, 0.0, 0.0],
                                "categories": [],
                                "categories_nodes": [],
                                "categories_segments": [],
                                "categories_sizes": []
                            },
                            {
                                "tree_param": { "num_nodes": "3", "num_deleted": "0", "size_leaf_vector": "0", "num_feature": "4" },
                                "left_children": [1, -1, -1],
                                "right_children": [2, -1, -1],
                                "parents": [2147483647, 0, 0],
                                "split_indices": [2, 0, 0],
                                "split_conditions": [0.0, -0.4, 0.9],
                                "default_left": [0, 0, 0],
                                "split_type": [1, 0, 0],
                                "base_weights": [0.0, -4.0, 9.0],
                                "sum_hessian": [10.0, 5.0, 5.0],
                                "loss_changes": [1.0, 0.0, 0.0],
                                "categories": [1, 3],
                                "categories_nodes": [0],
                                "categories_segments": [0],
                                "categories_sizes": [2]
                            }
                        ]
                    }
                }
            }
        }"#;
        let xgb_ens = TreeEnsemble::from_xgboost_json(xgb_json).unwrap();
        assert!(xgb_ens.has_extended_routing());
        assert!(xgb_ens.has_categorical_splits());

        // Mixed ensemble: standard numerical tree (depth <= 6 -> FlatArrayTree fast path)
        // + strict_< pure-numerical tree + zero-as-missing pure-numerical tree + cat right-bitset tree.
        let std_num = FlatTree::try_new(
            4,
            &[
                TreeNode::numerical_split(3, 0.25, 1, 2, true, 0),
                TreeNode::leaf(0.125, 0, 1),
                TreeNode::leaf(-0.25, 1, 1),
            ],
            None,
            Vec::new(),
        )
        .unwrap();
        let mixed_scalar = TreeEnsemble::try_new(
            4,
            vec![0.1],
            PostTransform::Sigmoid,
            vec![
                std_num.clone(),
                t_strict.clone(),
                t_zero_miss.clone(),
                t_cat_right.clone(),
            ],
        )
        .unwrap();
        // Pure-numerical extended ensemble (no categorical splits, HAS extended routing!).
        let num_ext_scalar = TreeEnsemble::try_new(
            4,
            vec![-0.2],
            PostTransform::Exp,
            vec![std_num.clone(), t_strict.clone(), t_zero_miss.clone()],
        )
        .unwrap();
        // Multi-output Softmax extended ensemble (K = 3).
        let ext_multi = TreeEnsemble::try_new(
            4,
            vec![0.1, -0.2, 0.05],
            PostTransform::Softmax,
            vec![
                t_strict,
                t_zero_miss,
                t_cat_right,
                std_num.clone(),
                std_num.clone(),
                std_num,
            ],
        )
        .unwrap();

        #[cfg(miri)]
        const N_ROWS: usize = 36;
        #[cfg(not(miri))]
        const N_ROWS: usize = 160;
        const N_COLS: usize = 4;

        let mut rm64 = Vec::with_capacity(N_ROWS * N_COLS);
        let f0_vals = [
            1.0_f64.next_down(),
            1.0,
            1.0_f64.next_up(),
            0.0,
            f64::NAN,
            -2.0,
        ];
        let f1_vals = [
            0.0,
            -0.0,
            z_thr,
            z_thr.next_up(),
            -10.0,
            -10.5,
            f64::NAN,
            5.0,
        ];
        let f2_vals = [0.0, 1.0, 2.0, 3.0, -1.0, 9999.0, f64::NAN];
        let f3_vals = [0.0, 0.25, 0.5, f64::NAN, -1.0];
        for r in 0..N_ROWS {
            rm64.push(f0_vals[r % f0_vals.len()]);
            rm64.push(f1_vals[(r / 2) % f1_vals.len()]);
            rm64.push(f2_vals[(r / 3) % f2_vals.len()]);
            rm64.push(f3_vals[(r / 5) % f3_vals.len()]);
        }
        let rm32: Vec<f32> = rm64.iter().map(|&v| v as f32).collect();
        let cm64 = dense_to_col_major(&rm64, N_ROWS, N_COLS);
        let cm32 = dense_to_col_major(&rm32, N_ROWS, N_COLS);
        let (ip64, idx64, val64) = dense_to_csr(&rm64, N_ROWS, N_COLS);
        let (ip32, idx32, val32) = dense_to_csr(&rm32, N_ROWS, N_COLS);

        let v_rm64 = RowMajorView::try_new(&rm64, N_ROWS, N_COLS).unwrap();
        let v_rm32 = RowMajorView::try_new(&rm32, N_ROWS, N_COLS).unwrap();
        let v_cm64 = ColMajorView::try_new(&cm64, N_ROWS, N_COLS).unwrap();
        let v_cm32 = ColMajorView::try_new(&cm32, N_ROWS, N_COLS).unwrap();
        let v_csr64 = CsrView::try_new(N_ROWS, N_COLS, &ip64, &idx64, &val64).unwrap();
        let v_csr32 = CsrView::try_new(N_ROWS, N_COLS, &ip32, &idx32, &val32).unwrap();

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();

        let scalar_ensembles = [
            ("lgb_imported", &lgb_ens),
            ("xgb_imported", &xgb_ens),
            ("mixed_scalar", &mixed_scalar),
            ("num_ext_scalar", &num_ext_scalar),
        ];

        for (name, ens) in scalar_ensembles {
            for raw_margin in [true, false] {
                let uses_exp = !raw_margin && ens.post_transform() != PostTransform::Identity;
                let ref64: Vec<f64> = (0..N_ROWS)
                    .map(|r| {
                        let row = &rm64[r * N_COLS..(r + 1) * N_COLS];
                        if raw_margin {
                            ens.predict_row_raw_f64(row).unwrap()
                        } else {
                            ens.predict_row_f64(row).unwrap()
                        }
                    })
                    .collect();
                let ref32: Vec<f64> = (0..N_ROWS)
                    .map(|r| {
                        let row = &rm32[r * N_COLS..(r + 1) * N_COLS];
                        if raw_margin {
                            ens.predict_row_raw_f32(row).unwrap()
                        } else {
                            ens.predict_row_f32(row).unwrap()
                        }
                    })
                    .collect();

                // Single-row `_into` must match scalar single-row to 0 ULP.
                let mut single_buf = [0.0_f64; 1];
                for r in 0..N_ROWS {
                    let row = &rm64[r * N_COLS..(r + 1) * N_COLS];
                    if raw_margin {
                        ens.predict_row_raw_f64_into(row, &mut single_buf).unwrap();
                    } else {
                        ens.predict_row_f64_into(row, &mut single_buf).unwrap();
                    }
                    assert_pred_match(
                        single_buf[0],
                        ref64[r],
                        uses_exp,
                        &format!("{name} into64 raw={raw_margin} r={r}"),
                    );
                }

                for pool in [&pool1, &pool4] {
                    for (tag, block, expected) in [
                        ("rm64", RowBlockView::from(v_rm64), &ref64),
                        ("cm64", RowBlockView::from(v_cm64), &ref64),
                        ("csr64", RowBlockView::from(v_csr64), &ref64),
                        ("rm32", RowBlockView::from(v_rm32), &ref32),
                        ("cm32", RowBlockView::from(v_cm32), &ref32),
                        ("csr32", RowBlockView::from(v_csr32), &ref32),
                    ] {
                        let got = ens.predict_block(block, raw_margin, pool).unwrap();
                        for (r, (&g, &e)) in got.iter().zip(expected).enumerate() {
                            assert_pred_match(
                                g,
                                e,
                                uses_exp,
                                &format!(
                                    "{name} {tag} raw={raw_margin} t={} r={r}",
                                    pool.num_threads()
                                ),
                            );
                        }
                    }

                    // Strided ColMajor slice verification.
                    let cm_slice = v_cm64.slice_rows(3..N_ROWS).unwrap();
                    let got_sub = ens
                        .predict_block(cm_slice.into(), raw_margin, pool)
                        .unwrap();
                    for (i, (&g, &e)) in got_sub.iter().zip(&ref64[3..]).enumerate() {
                        assert_pred_match(
                            g,
                            e,
                            uses_exp,
                            &format!("{name} cm64_strided raw={raw_margin} i={i}"),
                        );
                    }
                }
            }
        }

        // Verify exact analytical predictions on XGBoost imported model for tricky rows:
        // base_score = 0.5 -> logit(0.5) = 0.0.
        // Row [1.0, 0.0, 1.0, 0.0]: tree0 (1.0 < 1.0 false -> +0.8), tree1 (cat 1 in {1,3} -> right +0.9) => raw = 1.7.
        assert_eq!(
            xgb_ens
                .predict_row_raw_f64(&[1.0, 0.0, 1.0, 0.0])
                .unwrap()
                .to_bits(),
            (f64::from(0.8_f32) + f64::from(0.9_f32)).to_bits()
        );
        // Row [0.9999999, 0.0, -1.0, 0.0]: tree0 (<1.0 -> -0.6), tree1 (-1 not in {1,3} -> left -0.4) => raw = -1.0.
        assert_eq!(
            xgb_ens
                .predict_row_raw_f64(&[1.0_f64.next_down(), 0.0, -1.0, 0.0])
                .unwrap()
                .to_bits(),
            (f64::from(-0.6_f32) + f64::from(-0.4_f32)).to_bits()
        );
        // Row [NaN, 0.0, NaN, 0.0]: tree0 (default_left=0 -> +0.8), tree1 (default_left=0 -> +0.9).
        assert_eq!(
            xgb_ens
                .predict_row_raw_f64(&[f64::NAN, 0.0, f64::NAN, 0.0])
                .unwrap()
                .to_bits(),
            (f64::from(0.8_f32) + f64::from(0.9_f32)).to_bits()
        );

        // Verify exact analytical predictions on LightGBM imported model:
        // Root node 0: f1 zero-as-missing, thresh=-10.0, default_left=true -> left=node 1, right=leaf1 (0.5).
        // Node 1: f2 categorical, cats {1, 3} -> left=leaf0 (-0.75), right=leaf2 (1.25).
        assert_eq!(
            lgb_ens
                .predict_row_raw_f64(&[0.0, 0.0, 1.0, 0.0])
                .unwrap()
                .to_bits(),
            (-0.75_f64).to_bits()
        );
        assert_eq!(
            lgb_ens
                .predict_row_raw_f64(&[0.0, z_thr, 2.0, 0.0])
                .unwrap()
                .to_bits(),
            (1.25_f64).to_bits()
        );
        assert_eq!(
            lgb_ens
                .predict_row_raw_f64(&[0.0, z_thr.next_up(), 1.0, 0.0])
                .unwrap()
                .to_bits(),
            (0.5_f64).to_bits()
        );

        // Verify wide ColMajor (n_cols > COL_MAJOR_TILE_MAX_COLS) non-transposed extended routing.
        let wide_cols = COL_MAJOR_TILE_MAX_COLS + 4;
        let wide_tree = FlatTree::try_new(
            wide_cols,
            &[
                TreeNode::numerical_split_with_flags(
                    (wide_cols - 1) as u32,
                    1.0,
                    1,
                    2,
                    false,
                    true,
                    false,
                    0,
                ),
                TreeNode::leaf(-1.5, 0, 1),
                TreeNode::leaf(1.5, 1, 1),
            ],
            None,
            Vec::new(),
        )
        .unwrap();
        let wide_ens = TreeEnsemble::try_new(
            wide_cols,
            vec![0.25],
            PostTransform::Identity,
            vec![wide_tree],
        )
        .unwrap();
        let wide_rows = 24usize;
        let mut wide_rm = vec![0.0_f64; wide_rows * wide_cols];
        for r in 0..wide_rows {
            wide_rm[r * wide_cols + (wide_cols - 1)] = match r % 3 {
                0 => 1.0_f64.next_down(),
                1 => 1.0,
                _ => f64::NAN,
            };
        }
        let wide_cm = dense_to_col_major(&wide_rm, wide_rows, wide_cols);
        let wide_v_cm = ColMajorView::try_new(&wide_cm, wide_rows, wide_cols).unwrap();
        let wide_got = wide_ens
            .predict_block(wide_v_cm.into(), true, &pool4)
            .unwrap();
        for (r, &g) in wide_got.iter().enumerate() {
            let exp = wide_ens
                .predict_row_raw_f64(&wide_rm[r * wide_cols..(r + 1) * wide_cols])
                .unwrap();
            assert_eq!(g.to_bits(), exp.to_bits(), "wide cm extended r={r}");
        }

        // Multi-output Softmax extended routing across single-row and 1T/4T RowMajor/ColMajor/CSR.
        for raw_margin in [true, false] {
            let mut ref_m = vec![0.0_f64; N_ROWS * 3];
            for r in 0..N_ROWS {
                let row = &rm64[r * N_COLS..(r + 1) * N_COLS];
                if raw_margin {
                    ext_multi
                        .predict_row_raw_f64_into(row, &mut ref_m[r * 3..(r + 1) * 3])
                        .unwrap();
                } else {
                    ext_multi
                        .predict_row_f64_into(row, &mut ref_m[r * 3..(r + 1) * 3])
                        .unwrap();
                }
            }
            for pool in [&pool1, &pool4] {
                for block in [
                    RowBlockView::from(v_rm64),
                    RowBlockView::from(v_cm64),
                    RowBlockView::from(v_csr64),
                ] {
                    let got = ext_multi.predict_block(block, raw_margin, pool).unwrap();
                    for (i, (&g, &e)) in got.iter().zip(&ref_m).enumerate() {
                        assert_pred_match(
                            g,
                            e,
                            !raw_margin,
                            &format!("ext_multi raw={raw_margin} t={} i={i}", pool.num_threads()),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn issue_12_flat_tree_leaf_routing_strided_col_major_visitor_and_errors() {
        // Exact compact test from GitHub Issue #12:
        // Tree splitting feature 1 at 1.0 with EQUAL leaf values (0.75) in both leaves,
        // assigned dense leaf IDs 0 and 1.
        let tree_dl_true = FlatTree::try_new(
            2,
            &[
                TreeNode::numerical_split(1, 1.0, 1, 2, true, 0),
                TreeNode::leaf(0.75, 0, 1),
                TreeNode::leaf(0.75, 1, 1),
            ],
            None,
            Vec::new(),
        )
        .unwrap();
        assert_eq!(tree_dl_true.leaf_node_indices(), &[1, 2]);

        let tree_dl_false = FlatTree::try_new(
            2,
            &[
                TreeNode::numerical_split(1, 1.0, 1, 2, false, 0),
                TreeNode::leaf(0.75, 0, 1),
                TreeNode::leaf(0.75, 1, 1),
            ],
            None,
            Vec::new(),
        )
        .unwrap();

        // 3x2 column-major matrix with stride 4 backed by [7,8,9,999, 0,1,2,999], plus
        // adversarial NaN / +inf / -inf in the stride padding slots.
        for (pad0, pad1) in [
            (999.0_f64, 999.0_f64),
            (f64::NAN, f64::INFINITY),
            (f64::NEG_INFINITY, f64::NAN),
        ] {
            let cm_f64 = [7.0_f64, 8.0, 9.0, pad0, 0.0, 1.0, 2.0, pad1];
            let view_cm64 = ColMajorView::try_new_strided(&cm_f64, 3, 2, 4).unwrap();
            let mut out = [u32::MAX; 3];
            tree_dl_true
                .predict_leaf_block_seq_into(view_cm64.into(), &mut out)
                .unwrap();
            assert_eq!(out, [0, 0, 1]);

            // Match contiguous-row predict_leaf_f64 calls.
            let rows = [[7.0_f64, 0.0], [8.0, 1.0], [9.0, 2.0]];
            for (r, row) in rows.iter().enumerate() {
                assert_eq!(out[r], tree_dl_true.predict_leaf_f64(row).unwrap());
                let node_idx = tree_dl_true.leaf_node_indices()[out[r] as usize] as usize;
                assert!(tree_dl_true.nodes()[node_idx].is_leaf());
                assert_eq!(tree_dl_true.nodes()[node_idx].leaf_id(), out[r]);
            }

            // Visitor API matches predict_leaf_block_seq_into in exact ascending row order.
            let mut visited = Vec::new();
            tree_dl_true
                .visit_leaf_block_seq(view_cm64.into(), |r, lid| visited.push((r, lid)))
                .unwrap();
            assert_eq!(visited, vec![(0, 0), (1, 0), (2, 1)]);

            // f32 strided ColMajor parity with padding NaN/±inf excluded.
            let cm_f32: [f32; 8] = cm_f64.map(|v| v as f32);
            let view_cm32 = ColMajorView::try_new_strided(&cm_f32, 3, 2, 4).unwrap();
            let mut out32 = [u32::MAX; 3];
            tree_dl_true
                .predict_leaf_block_seq_into(view_cm32.into(), &mut out32)
                .unwrap();
            assert_eq!(out32, [0, 0, 1]);
        }

        // Row-major, contiguous ColMajor, and CSR (f32 & f64) parity including NaN missing routing.
        let rm64 = [7.0_f64, 0.0, 8.0, 1.0, 9.0, 2.0, 10.0, f64::NAN, 11.0, -0.0];
        let rm32: Vec<f32> = rm64.iter().map(|&v| v as f32).collect();
        let cm64 = dense_to_col_major(&rm64, 5, 2);
        let cm32 = dense_to_col_major(&rm32, 5, 2);
        let (ip64, idx64, val64) = dense_to_csr(&rm64, 5, 2);
        let (ip32, idx32, val32) = dense_to_csr(&rm32, 5, 2);

        let v_rm64 = RowMajorView::try_new(&rm64, 5, 2).unwrap();
        let v_rm32 = RowMajorView::try_new(&rm32, 5, 2).unwrap();
        let v_cm64 = ColMajorView::try_new(&cm64, 5, 2).unwrap();
        let v_cm32 = ColMajorView::try_new(&cm32, 5, 2).unwrap();
        let v_csr64 = CsrView::try_new(5, 2, &ip64, &idx64, &val64).unwrap();
        let v_csr32 = CsrView::try_new(5, 2, &ip32, &idx32, &val32).unwrap();

        for (tree, expected) in [
            (&tree_dl_true, [0u32, 0, 1, 0, 0]),
            (&tree_dl_false, [0u32, 0, 1, 1, 0]),
        ] {
            for block in [
                RowBlockView::from(v_rm64),
                RowBlockView::from(v_rm32),
                RowBlockView::from(v_cm64),
                RowBlockView::from(v_cm32),
                RowBlockView::from(v_csr64),
                RowBlockView::from(v_csr32),
            ] {
                let mut out = [99u32; 5];
                tree.predict_leaf_block_seq_into(block, &mut out).unwrap();
                assert_eq!(out, expected);

                let mut vis = Vec::new();
                tree.visit_leaf_block_seq(block, |r, lid| vis.push((r, lid)))
                    .unwrap();
                let exp_vis: Vec<(usize, u32)> = expected.iter().copied().enumerate().collect();
                assert_eq!(vis, exp_vis);
            }

            // Sliced strided ColMajor & offset CSR sub-view (indptr[0] > 0).
            for sub in [
                RowBlockView::from(v_cm64.slice_rows(1..5).unwrap()),
                RowBlockView::from(v_csr64.slice_rows(1..5).unwrap()),
            ] {
                let mut out_sub = [99u32; 4];
                tree.predict_leaf_block_seq_into(sub, &mut out_sub).unwrap();
                assert_eq!(out_sub, expected[1..5]);
            }
        }

        // Single-column strided ColMajorView (col_stride > n_rows) with inf in padding.
        let tree_1col = FlatTree::try_new(
            1,
            &[
                TreeNode::numerical_split(0, 0.5, 1, 2, true, 0),
                TreeNode::leaf(1.0, 0, 1),
                TreeNode::leaf(1.0, 1, 1),
            ],
            None,
            Vec::new(),
        )
        .unwrap();
        let col1_strided = [0.25_f64, 0.5, 0.75, f64::INFINITY, f64::NEG_INFINITY];
        let v_col1 = ColMajorView::try_new_strided(&col1_strided, 3, 1, 5).unwrap();
        assert!(v_col1.contiguous_data().is_none());
        let mut out1 = [u32::MAX; 3];
        tree_1col
            .predict_leaf_block_seq_into(v_col1.into(), &mut out1)
            .unwrap();
        assert_eq!(out1, [0, 0, 1]);

        // Stump tree (`max_depth == 0`) fast path.
        let stump = FlatTree::try_stump(2, 0.5, None).unwrap();
        let mut out_stump = [u32::MAX; 5];
        stump
            .predict_leaf_block_seq_into(v_cm64.into(), &mut out_stump)
            .unwrap();
        assert_eq!(out_stump, [0; 5]);

        // Categorical + extended-routing leaf IDs match predict_leaf_f64.
        let cat_tree = FlatTree::try_new(
            2,
            &[
                TreeNode::categorical_split(0, 0, 1, 1, 2, false, 0),
                TreeNode::leaf(0.0, 1, 1),
                TreeNode::numerical_split_with_flags(1, 1.0, 3, 4, true, true, false, 1),
                TreeNode::leaf(0.0, 2, 2),
                TreeNode::leaf(0.0, 0, 2),
            ],
            None,
            vec![1u64 << 2],
        )
        .unwrap();
        assert_eq!(cat_tree.leaf_node_indices(), &[4, 1, 3]);
        let cat_rm = [2.0_f64, 5.0, 1.0, 0.5, 1.0, 1.0, f64::NAN, f64::NAN];
        let cat_cm = dense_to_col_major(&cat_rm, 4, 2);
        let mut cat_out = [u32::MAX; 4];
        cat_tree
            .predict_leaf_block_seq_into(
                ColMajorView::try_new(&cat_cm, 4, 2).unwrap().into(),
                &mut cat_out,
            )
            .unwrap();
        assert_eq!(cat_out, [1, 2, 0, 2]);
        for r in 0..4 {
            assert_eq!(
                cat_out[r],
                cat_tree
                    .predict_leaf_f64(&cat_rm[r * 2..(r + 1) * 2])
                    .unwrap()
            );
        }

        // Error checks: short/long output, feature count mismatch, ±inf (untouched out / 0 visits),
        // and fractional categorical float.
        let mut short_out = [77u32; 2];
        assert!(matches!(
            tree_dl_true.predict_leaf_block_seq_into(v_rm64.into(), &mut short_out),
            Err(ArborError::ShapeMismatch {
                expected: 5,
                actual: 2,
                ..
            })
        ));
        assert_eq!(short_out, [77u32; 2]);

        let wrong_cols = RowMajorView::try_new(&[0.0_f64; 9], 3, 3).unwrap();
        let mut out3 = [88u32; 3];
        assert!(matches!(
            tree_dl_true.predict_leaf_block_seq_into(wrong_cols.into(), &mut out3),
            Err(ArborError::ShapeMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ));
        assert!(matches!(
            tree_dl_true.visit_leaf_block_seq(wrong_cols.into(), |_, _| panic!("must not visit")),
            Err(ArborError::ShapeMismatch {
                expected: 2,
                actual: 3,
                ..
            })
        ));

        let inf_cm = [7.0_f64, 8.0, 9.0, 999.0, 0.0, f64::NEG_INFINITY, 2.0, 999.0];
        let inf_view = ColMajorView::try_new_strided(&inf_cm, 3, 2, 4).unwrap();
        assert!(matches!(
            tree_dl_true.predict_leaf_block_seq_into(inf_view.into(), &mut out3),
            Err(ArborError::InvalidFloat { index: 3, value, .. }) if value == f64::NEG_INFINITY
        ));
        assert_eq!(out3, [88u32; 3]);
        assert!(matches!(
            tree_dl_true.visit_leaf_block_seq(inf_view.into(), |_, _| panic!("must not visit")),
            Err(ArborError::InvalidFloat { index: 3, value, .. }) if value == f64::NEG_INFINITY
        ));

        let bad_cat_rm = [2.0_f64, 0.0, 1.5, 0.0];
        let bad_cat_view = RowMajorView::try_new(&bad_cat_rm, 2, 2).unwrap();
        let mut cat_err_out = [0u32; 2];
        assert!(matches!(
            cat_tree.predict_leaf_block_seq_into(bad_cat_view.into(), &mut cat_err_out),
            Err(ArborError::InvalidData { ref reason, .. }) if reason.contains("row 1")
        ));
    }

    #[test]
    fn issue_17_pool_free_seq_prediction_zero_ulp_parity_across_all_layouts_and_transforms() {
        let mut rng = Xoshiro256PlusPlus::from_seed(0x0017_5E00_CAFE_BABE_u64);
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();

        #[cfg(miri)]
        const N_ROWS: usize = 25;
        #[cfg(not(miri))]
        const N_ROWS: usize = 137;
        const N_COLS: usize = 10;

        let trees: Vec<FlatTree> = (0..12)
            .map(|i| build_exact_depth_numerical_tree(&mut rng, N_COLS, i % 8, i % 2 == 1))
            .collect();

        // Cover every PostTransform including multi-output Sigmoid (K = 3 and K = 4).
        let ens_id =
            TreeEnsemble::try_new(N_COLS, vec![-0.25], PostTransform::Identity, trees.clone())
                .unwrap();
        let ens_sig1 =
            TreeEnsemble::try_new(N_COLS, vec![0.15], PostTransform::Sigmoid, trees.clone())
                .unwrap();
        let ens_exp =
            TreeEnsemble::try_new(N_COLS, vec![-0.3], PostTransform::Exp, trees.clone()).unwrap();
        let ens_soft = TreeEnsemble::try_new(
            N_COLS,
            vec![0.1, -0.2, 0.3],
            PostTransform::Softmax,
            trees.clone(),
        )
        .unwrap();
        let ens_ova4 = TreeEnsemble::try_new(
            N_COLS,
            vec![-0.5, 0.0, 0.25, 0.75],
            PostTransform::Sigmoid,
            trees.clone(),
        )
        .unwrap();

        // Exact K-binary oracle for multi-output Sigmoid: 4 independent scalar Sigmoid ensembles.
        let ova_scalar_oracles: Vec<TreeEnsemble> = (0..4)
            .map(|k| {
                let class_trees: Vec<FlatTree> = trees
                    .iter()
                    .enumerate()
                    .filter(|(t, _)| t % 4 == k)
                    .map(|(_, tr)| tr.clone())
                    .collect();
                TreeEnsemble::try_new(
                    N_COLS,
                    vec![ens_ova4.base_scores()[k]],
                    PostTransform::Sigmoid,
                    class_trees,
                )
                .unwrap()
            })
            .collect();

        let rm64 = generate_adversarial_features_f64(&mut rng, N_ROWS, N_COLS);
        let rm32: Vec<f32> = rm64.iter().map(|&v| v as f32).collect();
        let cm64 = dense_to_col_major(&rm64, N_ROWS, N_COLS);
        let cm32 = dense_to_col_major(&rm32, N_ROWS, N_COLS);
        let (ip64, idx64, val64) = dense_to_csr(&rm64, N_ROWS, N_COLS);
        let (ip32, idx32, val32) = dense_to_csr(&rm32, N_ROWS, N_COLS);

        // Build strided ColMajor buffers (stride = N_ROWS + 3) with NaN/+inf/-inf in padding.
        let stride = N_ROWS + 3;
        let mut cm64_strided = vec![0.0_f64; stride * N_COLS];
        let mut cm32_strided = vec![0.0_f32; stride * N_COLS];
        for c in 0..N_COLS {
            for r in 0..N_ROWS {
                cm64_strided[c * stride + r] = rm64[r * N_COLS + c];
                cm32_strided[c * stride + r] = rm32[r * N_COLS + c];
            }
            cm64_strided[c * stride + N_ROWS] = f64::NAN;
            cm64_strided[c * stride + N_ROWS + 1] = f64::INFINITY;
            cm64_strided[c * stride + N_ROWS + 2] = f64::NEG_INFINITY;
            cm32_strided[c * stride + N_ROWS] = f32::NAN;
            cm32_strided[c * stride + N_ROWS + 1] = f32::INFINITY;
            cm32_strided[c * stride + N_ROWS + 2] = f32::NEG_INFINITY;
        }

        let v_rm64 = RowMajorView::try_new(&rm64, N_ROWS, N_COLS).unwrap();
        let v_rm32 = RowMajorView::try_new(&rm32, N_ROWS, N_COLS).unwrap();
        let v_cm64 = ColMajorView::try_new(&cm64, N_ROWS, N_COLS).unwrap();
        let v_cm32 = ColMajorView::try_new(&cm32, N_ROWS, N_COLS).unwrap();
        let v_cm64_s =
            ColMajorView::try_new_strided(&cm64_strided, N_ROWS, N_COLS, stride).unwrap();
        let v_cm32_s =
            ColMajorView::try_new_strided(&cm32_strided, N_ROWS, N_COLS, stride).unwrap();
        let v_csr64 = CsrView::try_new(N_ROWS, N_COLS, &ip64, &idx64, &val64).unwrap();
        let v_csr32 = CsrView::try_new(N_ROWS, N_COLS, &ip32, &idx32, &val32).unwrap();

        for (tag, ens) in [
            ("identity", &ens_id),
            ("sigmoid1", &ens_sig1),
            ("exp", &ens_exp),
            ("softmax", &ens_soft),
            ("sigmoid_ova4", &ens_ova4),
        ] {
            let k = ens.num_outputs();
            for raw_margin in [true, false] {
                let uses_exp = !raw_margin && ens.post_transform() != PostTransform::Identity;
                let mut ref_1t_64 = vec![0.0_f64; N_ROWS * k];
                let mut ref_1t_32 = vec![0.0_f64; N_ROWS * k];
                ens.predict_block_into(v_rm64.into(), raw_margin, &mut ref_1t_64, &pool1)
                    .unwrap();
                ens.predict_block_into(v_rm32.into(), raw_margin, &mut ref_1t_32, &pool1)
                    .unwrap();

                // Verify all dedicated *_seq_into entry points + predict_block_seq_into match 1T
                // to 0 ULP across RowMajor, ColMajor (contig & strided with inf padding), and CSR.
                let mut got = vec![0.0_f64; N_ROWS * k];

                got.fill(f64::NAN);
                ens.predict_col_major_f64_seq_into(v_cm64, raw_margin, &mut got)
                    .unwrap();
                for (i, (&g, &e)) in got.iter().zip(&ref_1t_64).enumerate() {
                    assert_pred_match(
                        g,
                        e,
                        uses_exp,
                        &format!("{tag} cm64_seq raw={raw_margin} i={i}"),
                    );
                }

                got.fill(f64::NAN);
                ens.predict_col_major_f64_seq_into(v_cm64_s, raw_margin, &mut got)
                    .unwrap();
                for (i, (&g, &e)) in got.iter().zip(&ref_1t_64).enumerate() {
                    assert_pred_match(
                        g,
                        e,
                        uses_exp,
                        &format!("{tag} cm64_strided_seq raw={raw_margin} i={i}"),
                    );
                }

                got.fill(f64::NAN);
                ens.predict_col_major_f32_seq_into(v_cm32, raw_margin, &mut got)
                    .unwrap();
                for (i, (&g, &e)) in got.iter().zip(&ref_1t_32).enumerate() {
                    assert_pred_match(
                        g,
                        e,
                        uses_exp,
                        &format!("{tag} cm32_seq raw={raw_margin} i={i}"),
                    );
                }

                got.fill(f64::NAN);
                ens.predict_col_major_f32_seq_into(v_cm32_s, raw_margin, &mut got)
                    .unwrap();
                for (i, (&g, &e)) in got.iter().zip(&ref_1t_32).enumerate() {
                    assert_pred_match(
                        g,
                        e,
                        uses_exp,
                        &format!("{tag} cm32_strided_seq raw={raw_margin} i={i}"),
                    );
                }

                got.fill(f64::NAN);
                ens.predict_csr_f64_seq_into(v_csr64, raw_margin, &mut got)
                    .unwrap();
                for (i, (&g, &e)) in got.iter().zip(&ref_1t_64).enumerate() {
                    assert_pred_match(
                        g,
                        e,
                        uses_exp,
                        &format!("{tag} csr64_seq raw={raw_margin} i={i}"),
                    );
                }

                got.fill(f64::NAN);
                ens.predict_csr_f32_seq_into(v_csr32, raw_margin, &mut got)
                    .unwrap();
                for (i, (&g, &e)) in got.iter().zip(&ref_1t_32).enumerate() {
                    assert_pred_match(
                        g,
                        e,
                        uses_exp,
                        &format!("{tag} csr32_seq raw={raw_margin} i={i}"),
                    );
                }

                for (btag, block, expected) in [
                    ("rm64", RowBlockView::from(v_rm64), &ref_1t_64),
                    ("rm32", RowBlockView::from(v_rm32), &ref_1t_32),
                    ("cm64", RowBlockView::from(v_cm64), &ref_1t_64),
                    ("cm64_s", RowBlockView::from(v_cm64_s), &ref_1t_64),
                    ("cm32", RowBlockView::from(v_cm32), &ref_1t_32),
                    ("cm32_s", RowBlockView::from(v_cm32_s), &ref_1t_32),
                    ("csr64", RowBlockView::from(v_csr64), &ref_1t_64),
                    ("csr32", RowBlockView::from(v_csr32), &ref_1t_32),
                ] {
                    got.fill(f64::NAN);
                    ens.predict_block_seq_into(block, raw_margin, &mut got)
                        .unwrap();
                    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
                        assert_pred_match(
                            g,
                            e,
                            uses_exp,
                            &format!("{tag} block_seq {btag} raw={raw_margin} i={i}"),
                        );
                    }
                }
            }
        }

        // Verify multi-output Sigmoid (K=4) matches 4 independent scalar Sigmoid ensembles to 0 ULP
        // across single-row, seq, 1T, and 4T.
        for raw_margin in [true, false] {
            let mut ova_seq = vec![0.0_f64; N_ROWS * 4];
            let mut ova_4t = vec![0.0_f64; N_ROWS * 4];
            ens_ova4
                .predict_col_major_f64_seq_into(v_cm64_s, raw_margin, &mut ova_seq)
                .unwrap();
            ens_ova4
                .predict_block_into(v_cm64_s.into(), raw_margin, &mut ova_4t, &pool4)
                .unwrap();
            for c in 0..4 {
                let mut oracle_c = vec![0.0_f64; N_ROWS];
                ova_scalar_oracles[c]
                    .predict_col_major_f64_seq_into(v_cm64_s, raw_margin, &mut oracle_c)
                    .unwrap();
                for r in 0..N_ROWS {
                    assert_pred_match(
                        ova_seq[r * 4 + c],
                        oracle_c[r],
                        !raw_margin,
                        &format!("ova4_vs_oracle seq raw={raw_margin} r={r} c={c}"),
                    );
                    assert_pred_match(
                        ova_4t[r * 4 + c],
                        oracle_c[r],
                        !raw_margin,
                        &format!("ova4_vs_oracle 4t raw={raw_margin} r={r} c={c}"),
                    );
                }
            }
        }

        // Wide direct ColMajorView (`n_cols > COL_MAJOR_TILE_MAX_COLS`) strided + padding inf.
        let wide_cols = COL_MAJOR_TILE_MAX_COLS + 5;
        let wide_rows = 19usize;
        let wide_stride = wide_rows + 2;
        let wide_trees: Vec<FlatTree> = (0..6)
            .map(|i| build_exact_depth_numerical_tree(&mut rng, wide_cols, i % 5, false))
            .collect();
        let wide_ens = TreeEnsemble::try_new(
            wide_cols,
            vec![0.2, -0.1, 0.3],
            PostTransform::Sigmoid,
            wide_trees,
        )
        .unwrap();
        let wide_rm = generate_adversarial_features_f64(&mut rng, wide_rows, wide_cols);
        let mut wide_cm_s = vec![0.0_f64; wide_stride * wide_cols];
        for c in 0..wide_cols {
            for r in 0..wide_rows {
                wide_cm_s[c * wide_stride + r] = wide_rm[r * wide_cols + c];
            }
            wide_cm_s[c * wide_stride + wide_rows] = f64::INFINITY;
            wide_cm_s[c * wide_stride + wide_rows + 1] = f64::NAN;
        }
        let wide_v =
            ColMajorView::try_new_strided(&wide_cm_s, wide_rows, wide_cols, wide_stride).unwrap();
        let mut wide_seq = vec![0.0_f64; wide_rows * 3];
        let mut wide_1t = vec![0.0_f64; wide_rows * 3];
        wide_ens
            .predict_col_major_f64_seq_into(wide_v, false, &mut wide_seq)
            .unwrap();
        wide_ens
            .predict_block_into(wide_v.into(), false, &mut wide_1t, &pool1)
            .unwrap();
        for (i, (&g, &e)) in wide_seq.iter().zip(&wide_1t).enumerate() {
            assert_pred_match(g, e, true, &format!("wide strided cm64 seq i={i}"));
        }

        // Validation failure semantics on seq entry points (leaves `out` untouched).
        let mut sentinel = vec![123.0_f64; N_ROWS];
        let mut bad_cm = cm64_strided.clone();
        bad_cm[3 * stride + 5] = f64::NEG_INFINITY;
        let bad_v = ColMajorView::try_new_strided(&bad_cm, N_ROWS, N_COLS, stride).unwrap();
        assert!(matches!(
            ens_id.predict_col_major_f64_seq_into(bad_v, false, &mut sentinel),
            Err(ArborError::InvalidFloat { index, value, .. })
                if index == 5 * N_COLS + 3 && value == f64::NEG_INFINITY
        ));
        assert!(sentinel.iter().all(|&x| x == 123.0_f64));

        assert!(matches!(
            ens_id.predict_block_seq_into(v_cm64.into(), false, &mut sentinel[..N_ROWS - 1]),
            Err(ArborError::ShapeMismatch {
                expected: N_ROWS,
                actual,
                ..
            }) if actual == N_ROWS - 1
        ));
    }

    #[test]
    fn hybrid_top6_sparse_and_dense_tail_zero_ulp_parity() {
        let mut rng = Xoshiro256PlusPlus::from_seed(0x4859_4252_4944_0006_u64);
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();

        // Helper building unbalanced leaf-wise trees with configurable default_left mode.
        let build_leafwise_tree = |rng: &mut Xoshiro256PlusPlus,
                                   n_features: usize,
                                   num_leaves: usize,
                                   max_depth: usize,
                                   dl_mode: u8|
         -> FlatTree {
            struct Temp {
                is_leaf: bool,
                feat: u32,
                thresh: f64,
                dl: bool,
                l: usize,
                r: usize,
                val: f64,
                depth: usize,
            }
            let mut nodes = vec![Temp {
                is_leaf: true,
                feat: 0,
                thresh: 0.0,
                dl: true,
                l: 0,
                r: 0,
                val: 0.0,
                depth: 0,
            }];
            let mut leaves = vec![0usize];
            while leaves.len() < num_leaves {
                let elig: Vec<usize> = leaves
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, id)| nodes[id].depth < max_depth)
                    .map(|(pos, _)| pos)
                    .collect();
                if elig.is_empty() {
                    break;
                }
                let pick = if rng.next_u64() % 10 < 6 {
                    *elig
                        .iter()
                        .max_by_key(|&&pos| nodes[leaves[pos]].depth)
                        .unwrap()
                } else {
                    elig[(rng.next_u64() as usize) % elig.len()]
                };
                let nid = leaves.swap_remove(pick);
                let d = nodes[nid].depth + 1;
                let li = nodes.len();
                let ri = li + 1;
                let dl = match dl_mode {
                    0 => true,
                    1 => false,
                    _ => (rng.next_u64() & 1) == 0,
                };
                let thresh = match rng.next_u64() % 18 {
                    0 => f64::INFINITY,
                    1 => 0.0,
                    2 => -0.0,
                    3 => f64::from_bits(1),
                    4 => -f64::MAX,
                    5 => f64::MAX,
                    _ => (rng.next_f64() - 0.5) * 4.0,
                };
                nodes[nid].is_leaf = false;
                nodes[nid].feat = ((rng.next_u64() as usize) % n_features) as u32;
                nodes[nid].thresh = thresh;
                nodes[nid].dl = dl;
                nodes[nid].l = li;
                nodes[nid].r = ri;
                for _ in 0..2 {
                    nodes.push(Temp {
                        is_leaf: true,
                        feat: 0,
                        thresh: 0.0,
                        dl: true,
                        l: 0,
                        r: 0,
                        val: (rng.next_f64() - 0.5) * 0.25,
                        depth: d,
                    });
                }
                leaves.push(li);
                leaves.push(ri);
            }
            let mut lid = 0u32;
            let flat: Vec<TreeNode> = nodes
                .iter()
                .map(|t| {
                    let d = t.depth.min(usize::from(u8::MAX)) as u8;
                    if t.is_leaf {
                        let id = lid;
                        lid += 1;
                        TreeNode::leaf(t.val, id, d)
                    } else {
                        TreeNode::numerical_split(t.feat, t.thresh, t.l as u32, t.r as u32, t.dl, d)
                    }
                })
                .collect();
            FlatTree::try_new(n_features, &flat, None, Vec::new()).unwrap()
        };

        // Helper building a complete binary tree of exact depth `depth` (depth=7 => cont_mask == u64::MAX).
        let build_complete_tree = |rng: &mut Xoshiro256PlusPlus,
                                   n_features: usize,
                                   depth: usize,
                                   dl_mode: u8|
         -> FlatTree {
            let num_internal = (1usize << depth) - 1;
            let num_leaves = 1usize << depth;
            let mut flat = Vec::with_capacity(num_internal + num_leaves);
            for h in 0..num_internal {
                let d = (usize::BITS - (h + 1).leading_zeros() - 1) as u8;
                let feat = ((rng.next_u64() as usize) % n_features) as u32;
                let dl = match dl_mode {
                    0 => true,
                    1 => false,
                    _ => (rng.next_u64() & 1) == 0,
                };
                let thresh = match rng.next_u64() % 16 {
                    0 => f64::INFINITY,
                    1 => -0.0,
                    2 => 0.0,
                    _ => (rng.next_f64() - 0.5) * 3.0,
                };
                flat.push(TreeNode::numerical_split(
                    feat,
                    thresh,
                    ((h << 1) + 1) as u32,
                    ((h << 1) + 2) as u32,
                    dl,
                    d,
                ));
            }
            for lid in 0..num_leaves {
                let val = (rng.next_f64() - 0.5) * 0.25;
                flat.push(TreeNode::leaf(val, lid as u32, depth as u8));
            }
            FlatTree::try_new(n_features, &flat, None, Vec::new()).unwrap()
        };

        const N_COLS: usize = 10;

        // 1. Verify load_from_flat_tree_hybrid invariants across sparse (depth 7..=20 + 64) and
        //    dense (complete depth 7 => cont_mask == u64::MAX) trees.
        let mut scratch = ArrayTreeScratch::new();
        let complete_d7_dl_true = build_complete_tree(&mut rng, N_COLS, 7, 0);
        let (cm_all, any_dr_false) =
            scratch.load_from_flat_tree_hybrid(complete_d7_dl_true.nodes());
        assert_eq!(cm_all, u64::MAX);
        assert!(!any_dr_false);

        let complete_d7_mixed = build_complete_tree(&mut rng, N_COLS, 7, 2);
        let (cm_all2, _) = scratch.load_from_flat_tree_hybrid(complete_d7_mixed.nodes());
        assert_eq!(cm_all2, u64::MAX);

        let skew_d20 = build_exact_depth_numerical_tree(&mut rng, N_COLS, 20, true);
        let (cm_skew, _) = scratch.load_from_flat_tree_hybrid(skew_d20.nodes());
        assert_eq!(cm_skew.count_ones(), 1);

        let skew_d64 = build_exact_depth_numerical_tree(&mut rng, N_COLS, 64, true);
        let (cm_skew64, _) = scratch.load_from_flat_tree_hybrid(skew_d64.nodes());
        assert_eq!(cm_skew64.count_ones(), 1);

        // 2. Preserve IEEE-754 `-0.0` sign bit across hybrid sparse & dense tails (verifying no
        //    spurious `+ 0.0` addition happens for continuing rows before tail resolution).
        let neg_zero_tree = {
            let mut flat = Vec::new();
            // Right-leaning chain of depth 8 whose leaves are all `-0.0`.
            for d in 0..8usize {
                let left = (2 * d + 1) as u32;
                let right = (2 * d + 2) as u32;
                flat.push(TreeNode::numerical_split(
                    0, 0.0, left, right, true, d as u8,
                ));
                flat.push(TreeNode::leaf(-0.0, d as u32, (d + 1) as u8));
            }
            flat.push(TreeNode::leaf(-0.0, 8, 8));
            FlatTree::try_new(1, &flat, None, Vec::new()).unwrap()
        };
        let nz_ens =
            TreeEnsemble::try_new(1, vec![-0.0], PostTransform::Identity, vec![neg_zero_tree])
                .unwrap();
        let nz_rows: Vec<f64> = (0..73)
            .map(|i| if i % 2 == 0 { 1.0 } else { -0.0 })
            .collect();
        let nz_view = RowMajorView::try_new(&nz_rows, nz_rows.len(), 1).unwrap();
        let mut nz_out = vec![0.0_f64; nz_rows.len()];
        nz_ens
            .predict_row_major_f64_seq_into(nz_view, true, &mut nz_out)
            .unwrap();
        for (r, &got) in nz_out.iter().enumerate() {
            let single = nz_ens.predict_row_raw_f64(&nz_rows[r..r + 1]).unwrap();
            assert_eq!(
                got.to_bits(),
                single.to_bits(),
                "-0.0 sign-bit mismatch at row {r}"
            );
            assert!(got.is_sign_negative() && got == 0.0);
        }

        // 3. Build rich ensemble spanning depths 0..=20 + 64, leaf-wise num_leaves=31 (dl=true,
        //    dl=false, dl=mixed), and complete depth-7 dense-tail trees.
        let mut trees = Vec::new();
        #[cfg(miri)]
        let exact_depths: &[usize] = &[0, 6, 9];
        #[cfg(not(miri))]
        let exact_depths: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 18, 20, 64];
        for (i, &d) in exact_depths.iter().enumerate() {
            trees.push(build_exact_depth_numerical_tree(
                &mut rng,
                N_COLS,
                d,
                i % 2 == 1,
            ));
        }
        #[cfg(miri)]
        let (dl_modes, lw_depths): (&[u8], &[usize]) = (&[0, 2], &[9]);
        #[cfg(not(miri))]
        let (dl_modes, lw_depths): (&[u8], &[usize]) = (&[0, 1, 2], &[7, 9, 12, 15]);
        for &dl_mode in dl_modes {
            for &max_d in lw_depths {
                trees.push(build_leafwise_tree(&mut rng, N_COLS, 31, max_d, dl_mode));
            }
        }
        trees.push(complete_d7_dl_true);
        trees.push(complete_d7_mixed);
        #[cfg(not(miri))]
        trees.push(build_complete_tree(&mut rng, N_COLS, 7, 1));

        let ens_scalar =
            TreeEnsemble::try_new(N_COLS, vec![-0.125], PostTransform::Identity, trees.clone())
                .unwrap();
        let ens_multi = TreeEnsemble::try_new(
            N_COLS,
            vec![0.1, -0.2, 0.3, -0.05],
            PostTransform::Softmax,
            trees.clone(),
        )
        .unwrap();

        // Also test a mixed categorical + deep hybrid numerical ensemble.
        let mut mixed_trees = trees.clone();
        mixed_trees.insert(3, build_categorical_tree(&mut rng, N_COLS, 0, true));
        let ens_mixed_cat =
            TreeEnsemble::try_new(N_COLS, vec![0.25], PostTransform::Identity, mixed_trees)
                .unwrap();

        // Exercise tile boundary lengths: <16, 16, 17, 63, 64, 65, 129, 257 (under Miri: 17;
        // the 73-row `-0.0` test above already covers `> HYBRID_SUB_TILE = 64`).
        #[cfg(miri)]
        let row_counts: &[usize] = &[17];
        #[cfg(not(miri))]
        let row_counts: &[usize] = &[1, 7, 15, 16, 17, 63, 64, 65, 129, 257];

        for &n_rows in row_counts {
            let rm64 = generate_adversarial_features_f64(&mut rng, n_rows, N_COLS);
            let rm32: Vec<f32> = rm64.iter().map(|&v| v as f32).collect();
            let cm64 = dense_to_col_major(&rm64, n_rows, N_COLS);
            let cm32 = dense_to_col_major(&rm32, n_rows, N_COLS);
            let (ip64, idx64, val64) = dense_to_csr(&rm64, n_rows, N_COLS);
            let (ip32, idx32, val32) = dense_to_csr(&rm32, n_rows, N_COLS);

            let stride = n_rows + 3;
            let mut cm64_s = vec![f64::INFINITY; stride * N_COLS];
            let mut cm32_s = vec![f32::NEG_INFINITY; stride * N_COLS];
            for c in 0..N_COLS {
                for r in 0..n_rows {
                    cm64_s[c * stride + r] = rm64[r * N_COLS + c];
                    cm32_s[c * stride + r] = rm32[r * N_COLS + c];
                }
                cm64_s[c * stride + n_rows] = f64::NAN;
                cm32_s[c * stride + n_rows] = f32::NAN;
            }

            let v_rm64 = RowMajorView::try_new(&rm64, n_rows, N_COLS).unwrap();
            let v_rm32 = RowMajorView::try_new(&rm32, n_rows, N_COLS).unwrap();
            let v_cm64 = ColMajorView::try_new(&cm64, n_rows, N_COLS).unwrap();
            let v_cm32 = ColMajorView::try_new(&cm32, n_rows, N_COLS).unwrap();
            let v_cm64_s = ColMajorView::try_new_strided(&cm64_s, n_rows, N_COLS, stride).unwrap();
            let v_cm32_s = ColMajorView::try_new_strided(&cm32_s, n_rows, N_COLS, stride).unwrap();
            let v_csr64 = CsrView::try_new(n_rows, N_COLS, &ip64, &idx64, &val64).unwrap();
            let v_csr32 = CsrView::try_new(n_rows, N_COLS, &ip32, &idx32, &val32).unwrap();

            // Scalar exact 0-ULP oracle via predict_row_{f64,f32}.
            let oracle_s64: Vec<f64> = (0..n_rows)
                .map(|r| {
                    ens_scalar
                        .predict_row_f64(&rm64[r * N_COLS..(r + 1) * N_COLS])
                        .unwrap()
                })
                .collect();
            let oracle_s32: Vec<f64> = (0..n_rows)
                .map(|r| {
                    ens_scalar
                        .predict_row_f32(&rm32[r * N_COLS..(r + 1) * N_COLS])
                        .unwrap()
                })
                .collect();

            let mut out = vec![0.0_f64; n_rows];
            for (tag, block, oracle) in [
                ("rm64", RowBlockView::from(v_rm64), &oracle_s64),
                ("cm64", RowBlockView::from(v_cm64), &oracle_s64),
                ("cm64_s", RowBlockView::from(v_cm64_s), &oracle_s64),
                ("csr64", RowBlockView::from(v_csr64), &oracle_s64),
                ("rm32", RowBlockView::from(v_rm32), &oracle_s32),
                ("cm32", RowBlockView::from(v_cm32), &oracle_s32),
                ("cm32_s", RowBlockView::from(v_cm32_s), &oracle_s32),
                ("csr32", RowBlockView::from(v_csr32), &oracle_s32),
            ] {
                out.fill(f64::NAN);
                ens_scalar
                    .predict_block_seq_into(block, false, &mut out)
                    .unwrap();
                for (r, (&g, &e)) in out.iter().zip(oracle).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "hybrid scalar seq mismatch n_rows={n_rows} {tag} r={r}"
                    );
                }
                out.fill(f64::NAN);
                ens_scalar
                    .predict_block_into(block, false, &mut out, &pool1)
                    .unwrap();
                for (r, (&g, &e)) in out.iter().zip(oracle).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "hybrid scalar 1T mismatch n_rows={n_rows} {tag} r={r}"
                    );
                }
                out.fill(f64::NAN);
                ens_scalar
                    .predict_block_into(block, false, &mut out, &pool4)
                    .unwrap();
                for (r, (&g, &e)) in out.iter().zip(oracle).enumerate() {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "hybrid scalar NT mismatch n_rows={n_rows} {tag} r={r}"
                    );
                }
            }

            // Multi-output exact 0-ULP oracle (raw_margin = true AND false).
            let k = ens_multi.num_outputs();
            let mut oracle_m64_raw = vec![0.0_f64; n_rows * k];
            let mut oracle_m32_prob = vec![0.0_f64; n_rows * k];
            for r in 0..n_rows {
                ens_multi
                    .predict_row_raw_f64_into(
                        &rm64[r * N_COLS..(r + 1) * N_COLS],
                        &mut oracle_m64_raw[r * k..(r + 1) * k],
                    )
                    .unwrap();
                ens_multi
                    .predict_row_f32_into(
                        &rm32[r * N_COLS..(r + 1) * N_COLS],
                        &mut oracle_m32_prob[r * k..(r + 1) * k],
                    )
                    .unwrap();
            }
            let mut m_out = vec![0.0_f64; n_rows * k];
            for (tag, block, raw_margin, oracle) in [
                (
                    "m_rm64_raw",
                    RowBlockView::from(v_rm64),
                    true,
                    &oracle_m64_raw,
                ),
                (
                    "m_cm64s_raw",
                    RowBlockView::from(v_cm64_s),
                    true,
                    &oracle_m64_raw,
                ),
                (
                    "m_csr64_raw",
                    RowBlockView::from(v_csr64),
                    true,
                    &oracle_m64_raw,
                ),
                (
                    "m_rm32_prob",
                    RowBlockView::from(v_rm32),
                    false,
                    &oracle_m32_prob,
                ),
                (
                    "m_cm32s_prob",
                    RowBlockView::from(v_cm32_s),
                    false,
                    &oracle_m32_prob,
                ),
            ] {
                let uses_exp = !raw_margin;
                m_out.fill(f64::NAN);
                ens_multi
                    .predict_block_seq_into(block, raw_margin, &mut m_out)
                    .unwrap();
                for (i, (&g, &e)) in m_out.iter().zip(oracle).enumerate() {
                    assert_pred_match(g, e, uses_exp, &format!("{tag} seq n_rows={n_rows} i={i}"));
                }
                m_out.fill(f64::NAN);
                ens_multi
                    .predict_block_into(block, raw_margin, &mut m_out, &pool4)
                    .unwrap();
                for (i, (&g, &e)) in m_out.iter().zip(oracle).enumerate() {
                    assert_pred_match(g, e, uses_exp, &format!("{tag} NT n_rows={n_rows} i={i}"));
                }
            }

            // Mixed categorical + deep hybrid numerical ensemble (integer col 0 so cat splits succeed).
            let mut rm_cat = rm64.clone();
            for r in 0..n_rows {
                rm_cat[r * N_COLS] = if r % 7 == 0 {
                    f64::NAN
                } else {
                    (r % 11) as f64
                };
            }
            let v_cat = RowMajorView::try_new(&rm_cat, n_rows, N_COLS).unwrap();
            let mut cat_seq = vec![0.0_f64; n_rows];
            let mut cat_nt = vec![0.0_f64; n_rows];
            ens_mixed_cat
                .predict_row_major_f64_seq_into(v_cat, false, &mut cat_seq)
                .unwrap();
            ens_mixed_cat
                .predict_row_major_f64_into(v_cat, false, &mut cat_nt, &pool4)
                .unwrap();
            for r in 0..n_rows {
                let single = ens_mixed_cat
                    .predict_row_f64(&rm_cat[r * N_COLS..(r + 1) * N_COLS])
                    .unwrap();
                assert_eq!(cat_seq[r].to_bits(), single.to_bits());
                assert_eq!(cat_nt[r].to_bits(), single.to_bits());
            }
        }

        // 4. Wide ColMajor (> COL_MAJOR_TILE_MAX_COLS, direct contiguous + strided) with deep
        //    hybrid trees to exercise ColMajorContigSource and ColMajorStridedSource fast paths.
        let wide_cols = COL_MAJOR_TILE_MAX_COLS + 6;
        let wide_rows = if cfg!(miri) { 17 } else { 73 };
        let wide_stride = wide_rows + 3;
        #[cfg(miri)]
        let wide_trees = vec![
            build_leafwise_tree(&mut rng, wide_cols, 31, 10, 0),
            build_complete_tree(&mut rng, wide_cols, 7, 0),
        ];
        #[cfg(not(miri))]
        let wide_trees = vec![
            build_leafwise_tree(&mut rng, wide_cols, 31, 13, 0),
            build_leafwise_tree(&mut rng, wide_cols, 31, 11, 2),
            build_complete_tree(&mut rng, wide_cols, 7, 0),
            build_exact_depth_numerical_tree(&mut rng, wide_cols, 16, true),
        ];
        let wide_ens =
            TreeEnsemble::try_new(wide_cols, vec![0.5], PostTransform::Identity, wide_trees)
                .unwrap();
        let wide_rm = generate_adversarial_features_f64(&mut rng, wide_rows, wide_cols);
        let wide_cm_c = dense_to_col_major(&wide_rm, wide_rows, wide_cols);
        let mut wide_cm_s = vec![f64::INFINITY; wide_stride * wide_cols];
        for c in 0..wide_cols {
            for r in 0..wide_rows {
                wide_cm_s[c * wide_stride + r] = wide_rm[r * wide_cols + c];
            }
            wide_cm_s[c * wide_stride + wide_rows] = f64::NAN;
        }
        let v_wc = ColMajorView::try_new(&wide_cm_c, wide_rows, wide_cols).unwrap();
        let v_ws =
            ColMajorView::try_new_strided(&wide_cm_s, wide_rows, wide_cols, wide_stride).unwrap();
        let mut out_wc = vec![0.0_f64; wide_rows];
        let mut out_ws = vec![0.0_f64; wide_rows];
        wide_ens
            .predict_col_major_f64_seq_into(v_wc, false, &mut out_wc)
            .unwrap();
        wide_ens
            .predict_block_into(v_ws.into(), false, &mut out_ws, &pool4)
            .unwrap();
        for r in 0..wide_rows {
            let single = wide_ens
                .predict_row_f64(&wide_rm[r * wide_cols..(r + 1) * wide_cols])
                .unwrap();
            assert_eq!(out_wc[r].to_bits(), single.to_bits());
            assert_eq!(out_ws[r].to_bits(), single.to_bits());
        }
    }

    #[test]
    fn micro_batch_compact_avx2_f32_mixed_depth_zero_ulp_parity() {
        use crate::rng::SplitMix64;

        let mut rng = SplitMix64::new(0xB64_5EED);
        let n_cols = 20usize;

        // Mix stump (d=0), shallow (d=3), d=6 (complete FlatArrayTreeF32), and deep (d=8, pointer
        // fallback at B < 128) with both `<=` and `<` and mixed `default_left`.
        let mut trees = Vec::new();
        trees.push(
            FlatTree::try_new(n_cols, &[TreeNode::leaf(0.125, 0, 0)], None, Vec::new()).unwrap(),
        );
        for &(target_depth, strict_lt) in
            &[(3u32, false), (6u32, false), (6u32, true), (8u32, true)]
        {
            struct Tmp {
                depth: u32,
                is_leaf: bool,
                feat: u32,
                thr: f64,
                def_left: bool,
                left: u32,
                right: u32,
                val: f64,
            }
            let mut tmp = vec![Tmp {
                depth: 0,
                is_leaf: true,
                feat: 0,
                thr: 0.0,
                def_left: true,
                left: 0,
                right: 0,
                val: 0.0,
            }];
            let mut leaves = vec![0usize];
            for _ in 0..30 {
                let eligible: Vec<usize> = leaves
                    .iter()
                    .copied()
                    .filter(|&i| tmp[i].depth < target_depth)
                    .collect();
                if eligible.is_empty() {
                    break;
                }
                let pick = eligible[(rng.next_u64() as usize) % eligible.len()];
                let d = tmp[pick].depth;
                let li = tmp.len() as u32;
                let ri = li + 1;
                tmp[pick].is_leaf = false;
                tmp[pick].feat = ((rng.next_u64() as usize) % n_cols) as u32;
                tmp[pick].thr = ((rng.next_u64() as f64) / (u64::MAX as f64)) * 2.0 - 1.0;
                tmp[pick].def_left = (rng.next_u64() & 1) == 0;
                tmp[pick].left = li;
                tmp[pick].right = ri;
                for _ in 0..2 {
                    tmp.push(Tmp {
                        depth: d + 1,
                        is_leaf: true,
                        feat: 0,
                        thr: 0.0,
                        def_left: true,
                        left: 0,
                        right: 0,
                        val: ((rng.next_u64() & 0xFFFF) as f64 / 65536.0) - 0.5,
                    });
                }
                leaves.retain(|&x| x != pick);
                leaves.push(li as usize);
                leaves.push(ri as usize);
            }
            let mut leaf_id = 0u32;
            let nodes: Vec<TreeNode> = tmp
                .into_iter()
                .map(|t| {
                    if t.is_leaf {
                        let id = leaf_id;
                        leaf_id += 1;
                        TreeNode::leaf(t.val, id, t.depth as u8)
                    } else if strict_lt {
                        TreeNode::numerical_split_with_flags(
                            t.feat,
                            t.thr,
                            t.left,
                            t.right,
                            t.def_left,
                            true,
                            false,
                            t.depth as u8,
                        )
                    } else {
                        TreeNode::numerical_split(
                            t.feat,
                            t.thr,
                            t.left,
                            t.right,
                            t.def_left,
                            t.depth as u8,
                        )
                    }
                })
                .collect();
            trees.push(FlatTree::try_new(n_cols, &nodes, None, Vec::new()).unwrap());
        }

        let ens = TreeEnsemble::try_new(n_cols, vec![0.25], PostTransform::Sigmoid, trees).unwrap();
        let mut x: Vec<f32> = (0..96 * n_cols)
            .map(|i| {
                if i % 13 == 0 {
                    f32::NAN
                } else if i % 17 == 0 {
                    -0.0_f32
                } else {
                    ((rng.next_u64() as f64) / (u64::MAX as f64)) as f32 * 2.0 - 1.0
                }
            })
            .collect();
        x[1] = f32::MIN_POSITIVE;
        x[2] = -f32::MIN_POSITIVE;

        let pool = ThreadPool::new(2).unwrap();
        let batch_sizes: &[usize] = if cfg!(miri) {
            &[16usize, 24]
        } else {
            &[16usize, 32, 64, 96]
        };
        for &b in batch_sizes {
            let rv = RowMajorView::try_new(&x[..b * n_cols], b, n_cols).unwrap();
            for &raw_margin in &[true, false] {
                let mut out_seq = vec![0.0_f64; b];
                let mut out_par = vec![0.0_f64; b];
                ens.predict_block_seq_into(RowBlockView::from(rv), raw_margin, &mut out_seq)
                    .unwrap();
                ens.predict_block_into(RowBlockView::from(rv), raw_margin, &mut out_par, &pool)
                    .unwrap();
                for r in 0..b {
                    let row = &x[r * n_cols..(r + 1) * n_cols];
                    let expected = if raw_margin {
                        ens.predict_row_raw_f32(row).unwrap()
                    } else {
                        ens.predict_row_f32(row).unwrap()
                    };
                    if raw_margin || !cfg!(miri) {
                        assert_eq!(out_seq[r].to_bits(), expected.to_bits());
                        assert_eq!(out_par[r].to_bits(), expected.to_bits());
                    } else {
                        // Miri injects deliberate non-deterministic ULP jitter into `f64::exp()`.
                        assert!((out_seq[r] - expected).abs() <= 1e-12);
                        assert!((out_par[r] - expected).abs() <= 1e-12);
                    }
                }
            }
        }
    }
}
