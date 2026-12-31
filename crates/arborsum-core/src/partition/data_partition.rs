//! Zero-allocation parallel sample partitioner operating over [`DoubleIndexBuf`].

#![deny(unsafe_code)]

use core::sync::atomic::{AtomicU16, AtomicU64, Ordering};
use std::sync::Mutex;

use crate::arena::{DoubleIndexBuf, PerThreadScratch};
use crate::config::DeterminismConfig;
use crate::dataset::QuantizedDataset;
use crate::error::{ArborError, Result};
use crate::parallel::{CacheLineAligned, CachePadded, MAX_POOL_THREADS, ThreadPool};
use crate::partition::scalar::{
    DECISION_BLOCK_ROWS, compress_block_from_bitmap_scalar, eval_dense_u4_block_scalar,
    eval_dense_u8_block_scalar, eval_dense_u8_lut_block_scalar, eval_dense_u16_block_scalar,
    eval_sparse_block_scalar, partition_dense_u4_inplace_left_scalar,
    partition_dense_u8_inplace_left_scalar, partition_dense_u8_lut_inplace_left_scalar,
    partition_dense_u16_inplace_left_scalar, partition_sparse_inplace_left_scalar,
    scan_indices_bounds_and_sorted,
};
#[cfg(target_arch = "x86_64")]
use crate::partition::simd_x86::{
    compress_block_from_bitmap_avx2, compress_block_from_bitmap_avx512,
    eval_bundled_dense_u8_block_avx2, eval_bundled_dense_u8_block_avx512,
    eval_bundled_dense_u16_block_avx2, eval_bundled_dense_u16_block_avx512,
    eval_dense_u4_block_avx2, eval_dense_u4_block_avx512, eval_dense_u8_block_avx2,
    eval_dense_u8_block_avx512, eval_dense_u16_block_avx2, eval_dense_u16_block_avx512,
    partition_bundled_dense_u8_inplace_left_avx2, partition_bundled_dense_u8_inplace_left_avx512,
    partition_bundled_dense_u16_inplace_left_avx2, partition_bundled_dense_u16_inplace_left_avx512,
    partition_dense_u4_inplace_left_avx2, partition_dense_u4_inplace_left_avx512,
    partition_dense_u8_inplace_left_avx2, partition_dense_u8_inplace_left_avx512,
    partition_dense_u16_inplace_left_avx2, partition_dense_u16_inplace_left_avx512,
};
use crate::partition::{
    BundledSubFeatureWindow, NodeRange, PartitionBackend, PartitionColumn, PartitionEvalError,
    ScatterCursor, SplitDecision, is_avx2_available, is_partition_avx512_available,
};

/// Number of 512-row decision blocks grouped into one dynamic chunk in fast non-deterministic mode
/// (`8 * 512 = 4,096` rows = `16 KiB` of `u32` indices, fitting cleanly in L1d/L2).
#[cfg(not(miri))]
const FAST_CHUNK_BLOCKS: usize = 8;

/// Reduced chunk granularity under Miri so multi-chunk fast parallel paths execute quickly.
#[cfg(miri)]
const FAST_CHUNK_BLOCKS: usize = 1;

/// L2-resident row count threshold (`16,384` rows = `64 KiB` of `u32` indices) below which
/// splits run inline with zero 3-barrier thread-pool overhead.
#[cfg(not(miri))]
const FAST_SERIAL_THRESHOLD: usize = 16_384;

/// Reduced parallel threshold under Miri so `split_parallel_fast` is exercised under Miri.
#[cfg(miri)]
const FAST_SERIAL_THRESHOLD: usize = 64;

/// Maximum concurrent stack-allocated scatter slots per Pass-2 broadcast wave (`0` heap allocations).
const MAX_SCATTER_SLOTS: usize = 64;

/// Sentinel value in `err_sentinel: AtomicU64` indicating no Pass-1 evaluation error occurred.
const NO_ERR_SENTINEL: u64 = PartitionEvalError::NO_ERROR_SENTINEL;

/// Per-thread pre-allocated scratch state for hybrid-locality (`deterministic = false`) splits.
#[derive(Debug)]
struct ThreadPartitionState {
    /// Pre-reserved chunk IDs claimed by this thread during Pass 1 (`0` reallocations).
    claimed_chunks: Vec<u32>,
    /// Sum of left-going rows across all chunks claimed by this thread.
    left_total: usize,
    /// Sum of right-going rows across all chunks claimed by this thread.
    right_total: usize,
}

impl ThreadPartitionState {
    fn with_chunk_capacity(max_chunks: usize) -> Self {
        Self {
            claimed_chunks: Vec::with_capacity(max_chunks),
            left_total: 0,
            right_total: 0,
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.claimed_chunks.clear();
        self.left_total = 0;
        self.right_total = 0;
    }
}

/// Stack-allocated per-worker Pass-2 scatter assignment for deterministic prefix-sum splits.
struct DetScatterSlot<'a> {
    block_start: usize,
    block_end: usize,
    left_out: &'a mut [u32],
    right_out: &'a mut [u32],
}

/// Stack-allocated per-worker Pass-2 scatter assignment for hybrid-locality fast splits.
struct FastScatterSlot<'a> {
    left_out: &'a mut [u32],
    right_out: &'a mut [u32],
}

/// Stack-allocated per-worker slice pair for parallel copy-back.
struct CopyBackSlot<'a> {
    dst: &'a mut [u32],
    src: &'a [u32],
}

/// Feature index paired with its [`SplitDecision`] for [`DataPartition::split_feature`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeatureSplit<'a> {
    /// Zero-based feature index inside a [`QuantizedDataset`].
    pub feature: usize,
    /// Threshold or categorical bitset routing rule for `feature`.
    pub decision: SplitDecision<'a>,
}

impl<'a> FeatureSplit<'a> {
    /// Constructs a new [`FeatureSplit`] pairing `feature` with `decision`.
    #[inline]
    pub const fn new(feature: usize, decision: SplitDecision<'a>) -> Self {
        Self { feature, decision }
    }
}

/// Pre-allocated zero-iteration-allocation sample partitioner operating over [`DoubleIndexBuf`].
#[derive(Debug)]
pub struct DataPartition {
    num_rows: usize,
    backend: PartitionBackend,
    /// Pre-allocated 64B-aligned 512-row decision bitmap blocks (`125 KiB` per `1M` rows).
    decision_blocks: Vec<CacheLineAligned<[AtomicU64; 8]>>,
    /// Pre-allocated per-512-row-block left sample counts (`3.9 KiB` per `1M` rows).
    block_left_counts: Vec<AtomicU16>,
    /// Pre-allocated 128B-padded per-thread partition workspaces (`claimed_chunks` + totals).
    thread_scratch: PerThreadScratch<ThreadPartitionState>,
}

impl DataPartition {
    /// Pre-allocates reusable partition scratch structures for up to `num_rows` samples
    /// and `max_threads` worker threads.
    ///
    /// Rejects `num_rows == 0`, `num_rows > u32::MAX as usize`, `max_threads == 0`, or
    /// `max_threads > MAX_POOL_THREADS` with [`ArborError::InvalidConfig`].
    pub fn try_new(num_rows: usize, max_threads: usize) -> Result<Self> {
        if num_rows == 0 || u32::try_from(num_rows).is_err() {
            return Err(ArborError::InvalidConfig {
                field: "num_rows",
                reason: format!("must be in 1..={}, got {num_rows}", u32::MAX),
            });
        }
        if max_threads == 0 || max_threads > MAX_POOL_THREADS {
            return Err(ArborError::InvalidConfig {
                field: "max_threads",
                reason: format!("must be in 1..={MAX_POOL_THREADS}, got {max_threads}"),
            });
        }

        let num_blocks = num_rows.div_ceil(DECISION_BLOCK_ROWS);
        let max_chunks = num_blocks.div_ceil(FAST_CHUNK_BLOCKS);

        let mut decision_blocks = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            decision_blocks.push(CacheLineAligned::new([const { AtomicU64::new(0) }; 8]));
        }

        let mut block_left_counts = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            block_left_counts.push(AtomicU16::new(0));
        }

        let thread_scratch = PerThreadScratch::try_new_with(max_threads, |_| {
            ThreadPartitionState::with_chunk_capacity(max_chunks)
        })?;

        Ok(Self {
            num_rows,
            backend: PartitionBackend::Auto,
            decision_blocks,
            block_left_counts,
            thread_scratch,
        })
    }

    /// Estimates exact pre-flight heap allocation bytes for a [`DataPartition`] supporting
    /// `num_rows` samples and `max_threads` worker threads without allocating.
    pub fn estimated_bytes(num_rows: usize, max_threads: usize) -> Result<usize> {
        if num_rows == 0 || u32::try_from(num_rows).is_err() {
            return Err(ArborError::InvalidConfig {
                field: "num_rows",
                reason: format!("must be in 1..={}, got {num_rows}", u32::MAX),
            });
        }
        if max_threads == 0 || max_threads > MAX_POOL_THREADS {
            return Err(ArborError::InvalidConfig {
                field: "max_threads",
                reason: format!("must be in 1..={MAX_POOL_THREADS}, got {max_threads}"),
            });
        }

        const EST_FAST_CHUNK_BLOCKS: usize = 8;
        let num_blocks = num_rows.div_ceil(DECISION_BLOCK_ROWS);
        let max_chunks = num_blocks.div_ceil(EST_FAST_CHUNK_BLOCKS);

        let decision_bytes =
            num_blocks
                .checked_mul(64)
                .ok_or_else(|| ArborError::InvalidConfig {
                    field: "num_rows",
                    reason: format!(
                        "decision_blocks byte size for {num_rows} rows overflows usize"
                    ),
                })?;
        let left_count_bytes = num_blocks
            .checked_mul(core::mem::size_of::<AtomicU16>())
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "num_rows",
                reason: format!("block_left_counts byte size for {num_rows} rows overflows usize"),
            })?;
        let per_thread_state_bytes =
            core::mem::size_of::<CachePadded<ThreadPartitionState>>().max(128);
        let thread_state_bytes =
            max_threads
                .checked_mul(per_thread_state_bytes)
                .ok_or_else(|| ArborError::InvalidConfig {
                    field: "max_threads",
                    reason: format!(
                        "thread_scratch byte size for {max_threads} threads overflows usize"
                    ),
                })?;
        let chunk_list_bytes = max_threads
            .checked_mul(max_chunks)
            .and_then(|v| v.checked_mul(core::mem::size_of::<u32>()))
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "num_rows",
                reason: "claimed_chunks byte size overflows usize".to_string(),
            })?;

        decision_bytes
            .checked_add(left_count_bytes)
            .and_then(|v| v.checked_add(thread_state_bytes))
            .and_then(|v| v.checked_add(chunk_list_bytes))
            .ok_or_else(|| ArborError::InvalidConfig {
                field: "num_rows",
                reason: "total DataPartition estimated_bytes overflows usize".to_string(),
            })
    }

    /// Logical number of rows this partitioner was allocated for.
    #[inline]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Maximum thread-pool size supported without reallocation.
    #[inline]
    pub fn max_threads(&self) -> usize {
        self.thread_scratch.num_threads()
    }

    /// Currently configured execution backend ([`PartitionBackend::Auto`] by default).
    #[inline]
    pub fn backend(&self) -> PartitionBackend {
        self.backend
    }

    /// Configures the execution backend for subsequent [`Self::split`] calls without reallocating.
    #[inline]
    pub fn set_backend(&mut self, backend: PartitionBackend) {
        self.backend = backend;
    }

    /// Builder-style helper configuring the execution backend on construction.
    #[inline]
    pub fn with_backend(mut self, backend: PartitionBackend) -> Self {
        self.backend = backend;
        self
    }

    /// Full root [`NodeRange`] covering `0..self.num_rows()`.
    #[inline]
    pub fn root_range(&self) -> NodeRange {
        NodeRange::new(0, self.num_rows)
    }

    /// Partitions `indices.active()[range]` into contiguous `(left_range, right_range)` child
    /// slices with zero heap allocations, dispatching according to [`Self::backend`].
    ///
    /// - Under `determinism.deterministic == true`, preserves exact relative sample order and
    ///   produces bit-for-bit identical `indices.active()` across `1..=max_threads` threads.
    /// - Under `determinism.deterministic == false`, uses hybrid-locality dynamic chunking so
    ///   fast cores naturally claim and scatter more L2-warm work.
    /// - Returns [`ArborError::InvalidConfig`] if [`PartitionBackend::Avx2`] is selected on a
    ///   platform or runtime where AVX2 is unavailable.
    pub fn split(
        &mut self,
        indices: &mut DoubleIndexBuf,
        range: NodeRange,
        column: PartitionColumn<'_>,
        decision: SplitDecision<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<(NodeRange, NodeRange)> {
        let (left_r, right_r, out_side) =
            self.split_with_side(indices, range, 0, column, decision, determinism, pool)?;
        if out_side != 0 {
            parallel_copy_back(indices, range, pool);
        }
        Ok((left_r, right_r))
    }

    /// Ping-pong counterpart to [`Self::split`] operating directly on buffer side `src_side`
    /// (`0` = `indices.active()`, `1` = `indices.scratch()`), eliminating the parallel Pass-3
    /// copy-back and one barrier per non-degenerate parallel split.
    ///
    /// Returns `(left_range, right_range, dst_side)` where `dst_side` (`0` or `1`) identifies the
    /// buffer side holding the partitioned child indices:
    /// - Empty, trivial, serial, or degenerate (all-left / all-right) splits return `src_side`
    ///   (zero extra writes on degenerate parallel splits).
    /// - Non-degenerate parallel splits scatter `src[range] -> dst[range]` and return
    ///   `src_side ^ 1` with zero copy-back.
    #[allow(clippy::too_many_arguments)]
    pub fn split_with_side(
        &mut self,
        indices: &mut DoubleIndexBuf,
        range: NodeRange,
        src_side: u8,
        column: PartitionColumn<'_>,
        decision: SplitDecision<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<(NodeRange, NodeRange, u8)> {
        if src_side > 1 {
            return Err(ArborError::InvalidConfig {
                field: "src_side",
                reason: format!("must be 0 or 1, got {src_side}"),
            });
        }
        let backend = resolve_partition_backend(self.backend)?;
        determinism.validate()?;
        column.validate()?;

        if indices.len() != self.num_rows {
            return Err(ArborError::ShapeMismatch {
                context: "DataPartition::indices",
                expected: self.num_rows,
                actual: indices.len(),
            });
        }
        if column.num_rows() != self.num_rows {
            return Err(ArborError::ShapeMismatch {
                context: "DataPartition::column",
                expected: self.num_rows,
                actual: column.num_rows(),
            });
        }
        if pool.num_threads() > self.max_threads() {
            return Err(ArborError::ShapeMismatch {
                context: "DataPartition::pool",
                expected: self.max_threads(),
                actual: pool.num_threads(),
            });
        }

        range.validate(self.num_rows)?;
        decision.validate(column.num_bins())?;

        if range.len == 0 {
            return Ok((
                NodeRange::new(range.start, 0),
                NodeRange::new(range.start, 0),
                src_side,
            ));
        }

        if let PartitionColumn::Trivial { .. } = column {
            let _ = scan_indices_bounds_and_sorted(
                &side_slice(indices, src_side)[range.as_range()],
                self.num_rows,
            )?;
            let (l, r) = degenerate_ranges(range, decision.eval_bin(0));
            return Ok((l, r, src_side));
        }

        #[cfg(not(miri))]
        let det_serial_threshold = if determinism.deterministic_row_block_size >= 2048 {
            FAST_SERIAL_THRESHOLD
        } else {
            determinism.deterministic_row_block_size
        };
        #[cfg(miri)]
        let det_serial_threshold = determinism.deterministic_row_block_size;

        #[cfg(not(miri))]
        let ultra_sparse_serial = match column {
            PartitionColumn::SparseU8 { row_indices, .. }
            | PartitionColumn::SparseU16 { row_indices, .. }
            | PartitionColumn::BundledSparseU8 { row_indices, .. }
            | PartitionColumn::BundledSparseU16 { row_indices, .. } => {
                row_indices.len().saturating_mul(16) < range.len
            }
            _ => false,
        };
        #[cfg(miri)]
        let ultra_sparse_serial = false;

        let run_serial = pool.num_threads() == 1
            || ultra_sparse_serial
            || (determinism.deterministic && range.len <= det_serial_threshold)
            || (!determinism.deterministic && range.len <= FAST_SERIAL_THRESHOLD);

        if run_serial {
            let (l, r) = split_serial_on_side(indices, range, src_side, column, decision, backend)?;
            return Ok((l, r, src_side));
        }

        if determinism.deterministic {
            self.split_parallel_deterministic_with_side(
                indices, range, src_side, column, decision, pool, backend,
            )
        } else {
            self.split_parallel_fast_with_side(
                indices, range, src_side, column, decision, pool, backend,
            )
        }
    }

    /// Convenience bridge partitioning `indices.active()[range]` directly against
    /// `split.feature` of a [`QuantizedDataset`], enforcing exact per-feature `num_bins`
    /// validation with zero heap allocations.
    pub fn split_feature(
        &mut self,
        indices: &mut DoubleIndexBuf,
        range: NodeRange,
        dataset: &QuantizedDataset,
        split: FeatureSplit<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<(NodeRange, NodeRange)> {
        let column = dataset.partition_column(split.feature)?;
        self.split(indices, range, column, split.decision, determinism, pool)
    }

    /// Ping-pong convenience bridge partitioning buffer side `src_side` (`0` or `1`) of
    /// `indices` directly against `split.feature` of a [`QuantizedDataset`], returning
    /// `(left_range, right_range, dst_side)` with zero copy-back on parallel splits.
    #[allow(clippy::too_many_arguments)]
    pub fn split_feature_with_side(
        &mut self,
        indices: &mut DoubleIndexBuf,
        range: NodeRange,
        src_side: u8,
        dataset: &QuantizedDataset,
        split: FeatureSplit<'_>,
        determinism: &DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<(NodeRange, NodeRange, u8)> {
        let column = dataset.partition_column(split.feature)?;
        self.split_with_side(
            indices,
            range,
            src_side,
            column,
            split.decision,
            determinism,
            pool,
        )
    }

    /// Order-preserving two-pass parallel prefix-sum split (`1T == NT` bit-for-bit identical)
    /// reading from `src_side` and scattering into `src_side ^ 1` (or returning `src_side` on
    /// degenerate all-left/all-right splits with zero writes).
    #[allow(clippy::too_many_arguments)]
    fn split_parallel_deterministic_with_side(
        &mut self,
        indices: &mut DoubleIndexBuf,
        range: NodeRange,
        src_side: u8,
        column: PartitionColumn<'_>,
        decision: SplitDecision<'_>,
        pool: &ThreadPool,
        backend: ResolvedPartitionBackend,
    ) -> Result<(NodeRange, NodeRange, u8)> {
        let num_blocks = range.len.div_ceil(DECISION_BLOCK_ROWS);
        let lut = build_column_u8_lut(column, decision);
        let err_sentinel = AtomicU64::new(NO_ERR_SENTINEL);

        let chunk_blocks = if num_blocks >= pool.num_threads().saturating_mul(16) {
            FAST_CHUNK_BLOCKS
        } else {
            (num_blocks / (pool.num_threads().saturating_mul(2))).max(1)
        };

        // Pass 1: Dynamically claim 512-row blocks and populate cache-line-aligned decision bitmaps.
        {
            let src_range = &side_slice(indices, src_side)[range.as_range()];
            let decision_blocks = &self.decision_blocks[..num_blocks];
            let block_left_counts = &self.block_left_counts[..num_blocks];

            pool.for_each_dynamic(num_blocks, chunk_blocks, |_tid, block_range| {
                for b in block_range {
                    if err_sentinel.load(Ordering::Relaxed) != NO_ERR_SENTINEL {
                        return;
                    }
                    let row_start = b * DECISION_BLOCK_ROWS;
                    let row_end = (row_start + DECISION_BLOCK_ROWS).min(range.len);
                    let slice = &src_range[row_start..row_end];
                    match eval_block_dispatch(slice, column, decision, &lut, backend) {
                        Ok((words, left_cnt)) => {
                            store_decision_block(&decision_blocks[b], &words);
                            block_left_counts[b].store(left_cnt, Ordering::Relaxed);
                        }
                        Err(eval_err) => {
                            let _ = err_sentinel.compare_exchange(
                                NO_ERR_SENTINEL,
                                eval_err.pack_u64(),
                                Ordering::Relaxed,
                                Ordering::Relaxed,
                            );
                            return;
                        }
                    }
                }
            });
        }

        let observed_err = err_sentinel.load(Ordering::Relaxed);
        if observed_err != NO_ERR_SENTINEL {
            return Err(
                PartitionEvalError::unpack_u64(observed_err).into_arbor_error(self.num_rows)
            );
        }

        // Prefix reduction over compact `AtomicU16` block counts (L1d-resident).
        let mut total_left = 0usize;
        for cnt in &self.block_left_counts[..num_blocks] {
            total_left += usize::from(cnt.load(Ordering::Relaxed));
        }
        if total_left == 0 || total_left == range.len {
            let (l, r) = degenerate_ranges(range, total_left == range.len);
            return Ok((l, r, src_side));
        }

        let total_right = range.len - total_left;
        let parts = pool.num_threads().min(num_blocks).min(MAX_SCATTER_SLOTS);

        // Pass 2: Pre-split `&mut dst[range]` into `parts` disjoint super-ranges in strict
        // ascending block order `0..num_blocks` and scatter in parallel with zero allocations.
        {
            let (src_all, dst_all) = side_slices_mut(indices, src_side);
            let src_range = &src_all[range.as_range()];
            let dst_range = &mut dst_all[range.as_range()];
            let (mut rem_left, mut rem_right) = dst_range.split_at_mut(total_left);

            let slots: [CacheLineAligned<Mutex<Option<DetScatterSlot<'_>>>>; MAX_SCATTER_SLOTS] =
                [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_SCATTER_SLOTS];

            let base = num_blocks / parts;
            let rem = num_blocks % parts;
            for (t, slot) in slots.iter().take(parts).enumerate() {
                let b_start = t * base + t.min(rem);
                let b_end = b_start + base + usize::from(t < rem);
                let row_start = b_start * DECISION_BLOCK_ROWS;
                let row_end = (b_end * DECISION_BLOCK_ROWS).min(range.len);
                let sub_rows = row_end - row_start;

                let mut sub_left = 0usize;
                for cnt in &self.block_left_counts[b_start..b_end] {
                    sub_left += usize::from(cnt.load(Ordering::Relaxed));
                }
                let sub_right = sub_rows - sub_left;

                let (my_left, rest_l) = rem_left.split_at_mut(sub_left);
                let (my_right, rest_r) = rem_right.split_at_mut(sub_right);
                rem_left = rest_l;
                rem_right = rest_r;

                *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(DetScatterSlot {
                    block_start: b_start,
                    block_end: b_end,
                    left_out: my_left,
                    right_out: my_right,
                });
            }

            let decision_blocks = &self.decision_blocks[..num_blocks];
            let block_left_counts = &self.block_left_counts[..num_blocks];

            pool.broadcast_up_to(parts, |tid, _| {
                if tid < parts
                    && let Some(task) = slots[tid].lock().unwrap_or_else(|e| e.into_inner()).take()
                {
                    let mut cursor = ScatterCursor::new(task.left_out, task.right_out);
                    for b in task.block_start..task.block_end {
                        let row_start = b * DECISION_BLOCK_ROWS;
                        let row_end = (row_start + DECISION_BLOCK_ROWS).min(range.len);
                        let slice = &src_range[row_start..row_end];
                        let words = load_decision_block(&decision_blocks[b]);
                        let block_left = usize::from(block_left_counts[b].load(Ordering::Relaxed));
                        compress_block_dispatch(slice, &words, block_left, &mut cursor, backend);
                    }
                    debug_assert_eq!(cursor.n_left, cursor.left_out.len());
                    debug_assert_eq!(cursor.n_right, cursor.right_out.len());
                }
            });
        }

        Ok((
            NodeRange::new(range.start, total_left),
            NodeRange::new(range.start + total_left, total_right),
            src_side ^ 1,
        ))
    }

    /// Hybrid-locality unordered parallel split (`deterministic = false`) reading from `src_side`
    /// and scattering into `src_side ^ 1` (or returning `src_side` on degenerate splits).
    #[allow(clippy::too_many_arguments)]
    fn split_parallel_fast_with_side(
        &mut self,
        indices: &mut DoubleIndexBuf,
        range: NodeRange,
        src_side: u8,
        column: PartitionColumn<'_>,
        decision: SplitDecision<'_>,
        pool: &ThreadPool,
        backend: ResolvedPartitionBackend,
    ) -> Result<(NodeRange, NodeRange, u8)> {
        let num_threads = pool.num_threads();
        let num_blocks = range.len.div_ceil(DECISION_BLOCK_ROWS);
        let num_chunks = num_blocks.div_ceil(FAST_CHUNK_BLOCKS);
        let lut = build_column_u8_lut(column, decision);
        let err_sentinel = AtomicU64::new(NO_ERR_SENTINEL);

        for state in self.thread_scratch.iter_mut().take(num_threads) {
            state.reset();
        }

        // Pass 1: Dynamic chunk claiming with per-thread chunk recording (zero heap allocations).
        {
            let src_range = &side_slice(indices, src_side)[range.as_range()];
            let decision_blocks = &self.decision_blocks[..num_blocks];
            let block_left_counts = &self.block_left_counts[..num_blocks];

            self.thread_scratch.for_each_dynamic(
                pool,
                num_chunks,
                1,
                |_tid, state, chunk_range| {
                    for chunk_id in chunk_range {
                        if err_sentinel.load(Ordering::Relaxed) != NO_ERR_SENTINEL {
                            return;
                        }
                        let b_start = chunk_id * FAST_CHUNK_BLOCKS;
                        let b_end = (b_start + FAST_CHUNK_BLOCKS).min(num_blocks);
                        let mut chunk_left = 0usize;
                        let mut chunk_rows = 0usize;

                        for b in b_start..b_end {
                            let row_start = b * DECISION_BLOCK_ROWS;
                            let row_end = (row_start + DECISION_BLOCK_ROWS).min(range.len);
                            let slice = &src_range[row_start..row_end];
                            match eval_block_dispatch(slice, column, decision, &lut, backend) {
                                Ok((words, left_cnt)) => {
                                    store_decision_block(&decision_blocks[b], &words);
                                    block_left_counts[b].store(left_cnt, Ordering::Relaxed);
                                    chunk_left += usize::from(left_cnt);
                                    chunk_rows += slice.len();
                                }
                                Err(eval_err) => {
                                    let _ = err_sentinel.compare_exchange(
                                        NO_ERR_SENTINEL,
                                        eval_err.pack_u64(),
                                        Ordering::Relaxed,
                                        Ordering::Relaxed,
                                    );
                                    return;
                                }
                            }
                        }

                        state.claimed_chunks.push(chunk_id as u32);
                        state.left_total += chunk_left;
                        state.right_total += chunk_rows - chunk_left;
                    }
                },
            )?;
        }

        let observed_err = err_sentinel.load(Ordering::Relaxed);
        if observed_err != NO_ERR_SENTINEL {
            return Err(
                PartitionEvalError::unpack_u64(observed_err).into_arbor_error(self.num_rows)
            );
        }

        let mut total_left = 0usize;
        for state in self.thread_scratch.iter().take(num_threads) {
            total_left += state.left_total;
        }
        if total_left == 0 || total_left == range.len {
            let (l, r) = degenerate_ranges(range, total_left == range.len);
            return Ok((l, r, src_side));
        }

        let total_right = range.len - total_left;

        // Pass 2: Each worker scatters its own Pass-1 claimed chunks into disjoint slices of
        // `dst[range]` in waves of up to `MAX_SCATTER_SLOTS` (1 wave for <= 64 threads).
        {
            let (src_all, dst_all) = side_slices_mut(indices, src_side);
            let src_range = &src_all[range.as_range()];
            let dst_range = &mut dst_all[range.as_range()];
            let (mut rem_left, mut rem_right) = dst_range.split_at_mut(total_left);

            let decision_blocks = &self.decision_blocks[..num_blocks];
            let block_left_counts = &self.block_left_counts[..num_blocks];
            let thread_scratch = &self.thread_scratch;

            let mut wave_start = 0usize;
            while wave_start < num_threads {
                let wave_end = (wave_start + MAX_SCATTER_SLOTS).min(num_threads);
                let wave_len = wave_end - wave_start;

                let slots: [CacheLineAligned<Mutex<Option<FastScatterSlot<'_>>>>;
                    MAX_SCATTER_SLOTS] =
                    [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_SCATTER_SLOTS];

                for (offset, slot) in slots.iter().take(wave_len).enumerate() {
                    let tid = wave_start + offset;
                    if let Some(state) = thread_scratch.get(tid) {
                        let (my_left, rest_l) = rem_left.split_at_mut(state.left_total);
                        let (my_right, rest_r) = rem_right.split_at_mut(state.right_total);
                        rem_left = rest_l;
                        rem_right = rest_r;
                        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(FastScatterSlot {
                            left_out: my_left,
                            right_out: my_right,
                        });
                    }
                }

                pool.broadcast(|tid, _| {
                    if tid >= wave_start
                        && tid < wave_end
                        && let Some(task) = slots[tid - wave_start]
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .take()
                        && let Some(state) = thread_scratch.get(tid)
                    {
                        let mut cursor = ScatterCursor::new(task.left_out, task.right_out);
                        for &chunk_id_u32 in &state.claimed_chunks {
                            let chunk_id = chunk_id_u32 as usize;
                            let b_start = chunk_id * FAST_CHUNK_BLOCKS;
                            let b_end = (b_start + FAST_CHUNK_BLOCKS).min(num_blocks);
                            for b in b_start..b_end {
                                let row_start = b * DECISION_BLOCK_ROWS;
                                let row_end = (row_start + DECISION_BLOCK_ROWS).min(range.len);
                                let slice = &src_range[row_start..row_end];
                                let words = load_decision_block(&decision_blocks[b]);
                                let block_left =
                                    usize::from(block_left_counts[b].load(Ordering::Relaxed));
                                compress_block_dispatch(
                                    slice,
                                    &words,
                                    block_left,
                                    &mut cursor,
                                    backend,
                                );
                            }
                        }
                        debug_assert_eq!(cursor.n_left, cursor.left_out.len());
                        debug_assert_eq!(cursor.n_right, cursor.right_out.len());
                    }
                });

                wave_start = wave_end;
            }
        }

        Ok((
            NodeRange::new(range.start, total_left),
            NodeRange::new(range.start + total_left, total_right),
            src_side ^ 1,
        ))
    }
}

#[inline]
fn side_slice(indices: &DoubleIndexBuf, side: u8) -> &[u32] {
    if side == 0 {
        indices.active()
    } else {
        indices.scratch()
    }
}

#[inline]
fn side_slices_mut(indices: &mut DoubleIndexBuf, src_side: u8) -> (&mut [u32], &mut [u32]) {
    let (side0, side1) = indices.both_mut();
    if src_side == 0 {
        (side0, side1)
    } else {
        (side1, side0)
    }
}

/// Concrete runtime-resolved partition execution backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResolvedPartitionBackend {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

/// Resolves the concrete partition backend for this split call, rejecting explicit `Avx2` or
/// `Avx512` requests when unsupported on the current target/runtime.
#[inline]
pub(crate) fn resolve_partition_backend(
    backend: PartitionBackend,
) -> Result<ResolvedPartitionBackend> {
    match backend {
        PartitionBackend::Auto => {
            #[cfg(target_arch = "x86_64")]
            {
                if is_partition_avx512_available() {
                    return Ok(ResolvedPartitionBackend::Avx512);
                }
                if is_avx2_available() {
                    return Ok(ResolvedPartitionBackend::Avx2);
                }
            }
            Ok(ResolvedPartitionBackend::Scalar)
        }
        PartitionBackend::Scalar => Ok(ResolvedPartitionBackend::Scalar),
        PartitionBackend::Avx2 => {
            #[cfg(target_arch = "x86_64")]
            if is_avx2_available() {
                return Ok(ResolvedPartitionBackend::Avx2);
            }
            Err(ArborError::InvalidConfig {
                field: "backend",
                reason: "PartitionBackend::Avx2 requested, but AVX2 is unavailable on this target/runtime"
                    .to_string(),
            })
        }
        PartitionBackend::Avx512 => {
            #[cfg(target_arch = "x86_64")]
            if is_partition_avx512_available() {
                return Ok(ResolvedPartitionBackend::Avx512);
            }
            Err(ArborError::InvalidConfig {
                field: "backend",
                reason: "PartitionBackend::Avx512 requested, but AVX-512 (F+DQ+VL+BW) is unavailable on this target/runtime"
                    .to_string(),
            })
        }
    }
}

/// Constructs child `(left_range, right_range)` for a degenerate all-left or all-right split.
#[inline]
const fn degenerate_ranges(range: NodeRange, all_left: bool) -> (NodeRange, NodeRange) {
    if all_left {
        (
            NodeRange::new(range.start, range.len),
            NodeRange::new(range.start + range.len, 0),
        )
    } else {
        (
            NodeRange::new(range.start, 0),
            NodeRange::new(range.start, range.len),
        )
    }
}

#[inline]
pub(crate) fn build_column_u8_lut(
    column: PartitionColumn<'_>,
    decision: SplitDecision<'_>,
) -> [u64; 4] {
    match column {
        PartitionColumn::BundledDenseU8 { window, .. }
        | PartitionColumn::BundledSparseU8 { window, .. } => window.build_u8_lut(&decision),
        _ => decision.build_u8_lut(),
    }
}

/// Serial single-pass in-place-left / scratch-right partition on `src_side` with zero barrier overhead.
fn split_serial_on_side(
    indices: &mut DoubleIndexBuf,
    range: NodeRange,
    src_side: u8,
    column: PartitionColumn<'_>,
    decision: SplitDecision<'_>,
    backend: ResolvedPartitionBackend,
) -> Result<(NodeRange, NodeRange)> {
    let (src_all, dst_all) = side_slices_mut(indices, src_side);
    let active = &mut src_all[range.as_range()];
    let scratch = &mut dst_all[range.as_range()];

    match column {
        PartitionColumn::Trivial { .. } => Ok(degenerate_ranges(range, decision.eval_bin(0))),
        PartitionColumn::DenseU4 {
            num_rows,
            packed_bins,
            num_bins,
        } => {
            let (n_left, n_right) = partition_dense_u4_dispatch(
                active,
                scratch,
                num_rows,
                packed_bins,
                num_bins,
                decision,
                backend,
            )?;
            if n_right > 0 {
                active[n_left..range.len].copy_from_slice(&scratch[..n_right]);
            }
            Ok((
                NodeRange::new(range.start, n_left),
                NodeRange::new(range.start + n_left, n_right),
            ))
        }
        PartitionColumn::DenseU8 { bins, .. } => {
            let (n_left, n_right) =
                partition_dense_u8_dispatch(active, scratch, bins, decision, backend)?;
            if n_right > 0 {
                active[n_left..range.len].copy_from_slice(&scratch[..n_right]);
            }
            Ok((
                NodeRange::new(range.start, n_left),
                NodeRange::new(range.start + n_left, n_right),
            ))
        }
        PartitionColumn::DenseU16 { bins, num_bins } => {
            let (n_left, n_right) =
                partition_dense_u16_dispatch(active, scratch, bins, num_bins, decision, backend)?;
            if n_right > 0 {
                active[n_left..range.len].copy_from_slice(&scratch[..n_right]);
            }
            Ok((
                NodeRange::new(range.start, n_left),
                NodeRange::new(range.start + n_left, n_right),
            ))
        }
        PartitionColumn::SparseU8 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb_goes_left = decision.eval_bin(u16::from(most_freq_bin));
            let (n_left, n_right, modified) = partition_sparse_inplace_left_scalar(
                active,
                scratch,
                num_rows,
                row_indices,
                bins,
                mfb_goes_left,
                |_, b| Ok(decision.eval_bin(u16::from(b))),
            )?;
            if modified && n_right > 0 {
                active[n_left..range.len].copy_from_slice(&scratch[..n_right]);
            }
            Ok((
                NodeRange::new(range.start, n_left),
                NodeRange::new(range.start + n_left, n_right),
            ))
        }
        PartitionColumn::SparseU16 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb_goes_left = decision.eval_bin(most_freq_bin);
            let (n_left, n_right, modified) = partition_sparse_inplace_left_scalar(
                active,
                scratch,
                num_rows,
                row_indices,
                bins,
                mfb_goes_left,
                |_, b| Ok(decision.eval_bin(b)),
            )?;
            if modified && n_right > 0 {
                active[n_left..range.len].copy_from_slice(&scratch[..n_right]);
            }
            Ok((
                NodeRange::new(range.start, n_left),
                NodeRange::new(range.start + n_left, n_right),
            ))
        }
        PartitionColumn::BundledDenseU8 { bins, window } => {
            let lut = window.build_u8_lut(&decision);
            let (n_left, n_right) = partition_bundled_dense_u8_dispatch(
                active,
                scratch,
                bins,
                &lut,
                window.total_bundle_bins,
                backend,
            )?;
            if n_right > 0 {
                active[n_left..range.len].copy_from_slice(&scratch[..n_right]);
            }
            Ok((
                NodeRange::new(range.start, n_left),
                NodeRange::new(range.start + n_left, n_right),
            ))
        }
        PartitionColumn::BundledSparseU8 {
            num_rows,
            row_indices,
            bins,
            window,
        } => {
            let lut = window.build_u8_lut(&decision);
            let mfb_goes_left = decision.eval_bin(window.most_freq_bin);
            let limit = window.total_bundle_bins;
            let (n_left, n_right, modified) = partition_sparse_inplace_left_scalar(
                active,
                scratch,
                num_rows,
                row_indices,
                bins,
                mfb_goes_left,
                |rid, eb| {
                    if eb == 0 {
                        return Err(PartitionEvalError::ZeroBundledSparseBin(rid));
                    }
                    if u16::from(eb) >= limit {
                        return Err(PartitionEvalError::InvalidBin {
                            bin: u16::from(eb),
                            limit,
                        });
                    }
                    Ok(((lut[(eb >> 6) as usize] >> (eb & 63)) & 1) != 0)
                },
            )?;
            if modified && n_right > 0 {
                active[n_left..range.len].copy_from_slice(&scratch[..n_right]);
            }
            Ok((
                NodeRange::new(range.start, n_left),
                NodeRange::new(range.start + n_left, n_right),
            ))
        }
        PartitionColumn::BundledDenseU16 { bins, window } => {
            let (n_left, n_right) = partition_bundled_dense_u16_dispatch(
                active, scratch, bins, window, decision, backend,
            )?;
            if n_right > 0 {
                active[n_left..range.len].copy_from_slice(&scratch[..n_right]);
            }
            Ok((
                NodeRange::new(range.start, n_left),
                NodeRange::new(range.start + n_left, n_right),
            ))
        }
        PartitionColumn::BundledSparseU16 {
            num_rows,
            row_indices,
            bins,
            window,
        } => {
            let mfb_goes_left = decision.eval_bin(window.most_freq_bin);
            let limit = window.total_bundle_bins;
            let (n_left, n_right, modified) = partition_sparse_inplace_left_scalar(
                active,
                scratch,
                num_rows,
                row_indices,
                bins,
                mfb_goes_left,
                |rid, eb| {
                    if eb == 0 {
                        return Err(PartitionEvalError::ZeroBundledSparseBin(rid));
                    }
                    if eb >= limit {
                        return Err(PartitionEvalError::InvalidBin { bin: eb, limit });
                    }
                    Ok(decision.eval_bin(window.decode_bin(eb)))
                },
            )?;
            if modified && n_right > 0 {
                active[n_left..range.len].copy_from_slice(&scratch[..n_right]);
            }
            Ok((
                NodeRange::new(range.start, n_left),
                NodeRange::new(range.start + n_left, n_right),
            ))
        }
    }
}

#[inline]
fn partition_dense_u4_dispatch(
    active: &mut [u32],
    right_scratch: &mut [u32],
    num_rows: usize,
    packed_bins: &[u8],
    num_bins: u16,
    decision: SplitDecision<'_>,
    backend: ResolvedPartitionBackend,
) -> Result<(usize, usize)> {
    match backend {
        #[cfg(target_arch = "x86_64")]
        ResolvedPartitionBackend::Avx512 => partition_dense_u4_inplace_left_avx512(
            active,
            right_scratch,
            num_rows,
            packed_bins,
            num_bins,
            decision,
        ),
        #[cfg(target_arch = "x86_64")]
        ResolvedPartitionBackend::Avx2 => partition_dense_u4_inplace_left_avx2(
            active,
            right_scratch,
            num_rows,
            packed_bins,
            num_bins,
            decision,
        ),
        ResolvedPartitionBackend::Scalar => partition_dense_u4_inplace_left_scalar(
            active,
            right_scratch,
            num_rows,
            packed_bins,
            num_bins,
            decision,
        ),
    }
}

#[inline]
fn partition_dense_u8_dispatch(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u8],
    decision: SplitDecision<'_>,
    backend: ResolvedPartitionBackend,
) -> Result<(usize, usize)> {
    match backend {
        #[cfg(target_arch = "x86_64")]
        ResolvedPartitionBackend::Avx512 => {
            partition_dense_u8_inplace_left_avx512(active, right_scratch, bins, decision)
        }
        #[cfg(target_arch = "x86_64")]
        ResolvedPartitionBackend::Avx2 => {
            partition_dense_u8_inplace_left_avx2(active, right_scratch, bins, decision)
        }
        ResolvedPartitionBackend::Scalar => {
            partition_dense_u8_inplace_left_scalar(active, right_scratch, bins, decision)
        }
    }
}

#[inline]
fn partition_bundled_dense_u8_dispatch(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u8],
    lut: &[u64; 4],
    total_bundle_bins: u16,
    backend: ResolvedPartitionBackend,
) -> Result<(usize, usize)> {
    match backend {
        #[cfg(target_arch = "x86_64")]
        ResolvedPartitionBackend::Avx512 => partition_bundled_dense_u8_inplace_left_avx512(
            active,
            right_scratch,
            bins,
            lut,
            total_bundle_bins,
        ),
        #[cfg(target_arch = "x86_64")]
        ResolvedPartitionBackend::Avx2 => partition_bundled_dense_u8_inplace_left_avx2(
            active,
            right_scratch,
            bins,
            lut,
            total_bundle_bins,
        ),
        ResolvedPartitionBackend::Scalar => partition_dense_u8_lut_inplace_left_scalar(
            active,
            right_scratch,
            bins,
            lut,
            total_bundle_bins,
        ),
    }
}

#[inline]
fn partition_dense_u16_dispatch(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u16],
    num_bins: u16,
    decision: SplitDecision<'_>,
    backend: ResolvedPartitionBackend,
) -> Result<(usize, usize)> {
    match backend {
        #[cfg(target_arch = "x86_64")]
        ResolvedPartitionBackend::Avx512 => {
            partition_dense_u16_inplace_left_avx512(active, right_scratch, bins, num_bins, decision)
        }
        #[cfg(target_arch = "x86_64")]
        ResolvedPartitionBackend::Avx2 => {
            partition_dense_u16_inplace_left_avx2(active, right_scratch, bins, num_bins, decision)
        }
        ResolvedPartitionBackend::Scalar => {
            partition_dense_u16_inplace_left_scalar(active, right_scratch, bins, num_bins, |b| {
                decision.eval_bin(b)
            })
        }
    }
}

#[inline]
fn partition_bundled_dense_u16_dispatch(
    active: &mut [u32],
    right_scratch: &mut [u32],
    bins: &[u16],
    window: BundledSubFeatureWindow,
    decision: SplitDecision<'_>,
    backend: ResolvedPartitionBackend,
) -> Result<(usize, usize)> {
    match backend {
        #[cfg(target_arch = "x86_64")]
        ResolvedPartitionBackend::Avx512 => partition_bundled_dense_u16_inplace_left_avx512(
            active,
            right_scratch,
            bins,
            window,
            decision,
        ),
        #[cfg(target_arch = "x86_64")]
        ResolvedPartitionBackend::Avx2 => partition_bundled_dense_u16_inplace_left_avx2(
            active,
            right_scratch,
            bins,
            window,
            decision,
        ),
        ResolvedPartitionBackend::Scalar => partition_dense_u16_inplace_left_scalar(
            active,
            right_scratch,
            bins,
            window.total_bundle_bins,
            |eb| decision.eval_bin(window.decode_bin(eb)),
        ),
    }
}

/// Evaluates one `<= 512`-row decision bitmap block (`left_bits`: `bit == 1` => LEFT), returning
/// a zero-allocation [`PartitionEvalError`] so workers avoid formatting strings inside parallel epochs.
#[inline]
pub(crate) fn eval_block_dispatch(
    indices: &[u32],
    column: PartitionColumn<'_>,
    decision: SplitDecision<'_>,
    lut: &[u64; 4],
    backend: ResolvedPartitionBackend,
) -> core::result::Result<([u64; 8], u16), PartitionEvalError> {
    match column {
        PartitionColumn::Trivial { .. } => unreachable!("Trivial handled before parallel dispatch"),
        PartitionColumn::DenseU4 {
            num_rows,
            packed_bins,
            num_bins,
        } => match backend {
            #[cfg(target_arch = "x86_64")]
            ResolvedPartitionBackend::Avx512 => {
                eval_dense_u4_block_avx512(indices, num_rows, packed_bins, num_bins, decision)
            }
            #[cfg(target_arch = "x86_64")]
            ResolvedPartitionBackend::Avx2 => {
                eval_dense_u4_block_avx2(indices, num_rows, packed_bins, num_bins, decision)
            }
            ResolvedPartitionBackend::Scalar => {
                eval_dense_u4_block_scalar(indices, num_rows, packed_bins, num_bins, decision)
            }
        },
        PartitionColumn::DenseU8 { bins, .. } => match backend {
            #[cfg(target_arch = "x86_64")]
            ResolvedPartitionBackend::Avx512 => {
                eval_dense_u8_block_avx512(indices, bins, decision, lut)
            }
            #[cfg(target_arch = "x86_64")]
            ResolvedPartitionBackend::Avx2 => {
                eval_dense_u8_block_avx2(indices, bins, decision, lut).map_err(|_| {
                    let num_rows = bins.len();
                    for &rid in indices {
                        if (rid as usize) >= num_rows {
                            return PartitionEvalError::OobIndex(rid);
                        }
                    }
                    PartitionEvalError::OobIndex(indices.first().copied().unwrap_or(u32::MAX))
                })
            }
            ResolvedPartitionBackend::Scalar => eval_dense_u8_block_scalar(indices, bins, lut),
        },
        PartitionColumn::DenseU16 { bins, num_bins } => match backend {
            #[cfg(target_arch = "x86_64")]
            ResolvedPartitionBackend::Avx512 => {
                eval_dense_u16_block_avx512(indices, bins, num_bins, decision)
            }
            #[cfg(target_arch = "x86_64")]
            ResolvedPartitionBackend::Avx2 => {
                eval_dense_u16_block_avx2(indices, bins, num_bins, decision)
            }
            ResolvedPartitionBackend::Scalar => {
                eval_dense_u16_block_scalar(indices, bins, num_bins, |b| decision.eval_bin(b))
            }
        },
        PartitionColumn::SparseU8 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb_goes_left = decision.eval_bin(u16::from(most_freq_bin));
            eval_sparse_block_scalar(
                indices,
                num_rows,
                row_indices,
                bins,
                mfb_goes_left,
                |_, b| Ok(decision.eval_bin(u16::from(b))),
            )
        }
        PartitionColumn::SparseU16 {
            num_rows,
            row_indices,
            bins,
            most_freq_bin,
            ..
        } => {
            let mfb_goes_left = decision.eval_bin(most_freq_bin);
            eval_sparse_block_scalar(
                indices,
                num_rows,
                row_indices,
                bins,
                mfb_goes_left,
                |_, b| Ok(decision.eval_bin(b)),
            )
        }
        PartitionColumn::BundledDenseU8 { bins, window } => match backend {
            #[cfg(target_arch = "x86_64")]
            ResolvedPartitionBackend::Avx512 => {
                eval_bundled_dense_u8_block_avx512(indices, bins, lut, window.total_bundle_bins)
            }
            #[cfg(target_arch = "x86_64")]
            ResolvedPartitionBackend::Avx2 => {
                eval_bundled_dense_u8_block_avx2(indices, bins, lut, window.total_bundle_bins)
            }
            ResolvedPartitionBackend::Scalar => {
                eval_dense_u8_lut_block_scalar(indices, bins, lut, window.total_bundle_bins)
            }
        },
        PartitionColumn::BundledSparseU8 {
            num_rows,
            row_indices,
            bins,
            window,
        } => {
            let mfb_goes_left = decision.eval_bin(window.most_freq_bin);
            let limit = window.total_bundle_bins;
            eval_sparse_block_scalar(
                indices,
                num_rows,
                row_indices,
                bins,
                mfb_goes_left,
                |rid, eb| {
                    if eb == 0 {
                        return Err(PartitionEvalError::ZeroBundledSparseBin(rid));
                    }
                    if u16::from(eb) >= limit {
                        return Err(PartitionEvalError::InvalidBin {
                            bin: u16::from(eb),
                            limit,
                        });
                    }
                    Ok(((lut[(eb >> 6) as usize] >> (eb & 63)) & 1) != 0)
                },
            )
        }
        PartitionColumn::BundledDenseU16 { bins, window } => match backend {
            #[cfg(target_arch = "x86_64")]
            ResolvedPartitionBackend::Avx512 => {
                eval_bundled_dense_u16_block_avx512(indices, bins, window, decision)
            }
            #[cfg(target_arch = "x86_64")]
            ResolvedPartitionBackend::Avx2 => {
                eval_bundled_dense_u16_block_avx2(indices, bins, window, decision)
            }
            ResolvedPartitionBackend::Scalar => {
                eval_dense_u16_block_scalar(indices, bins, window.total_bundle_bins, |eb| {
                    decision.eval_bin(window.decode_bin(eb))
                })
            }
        },
        PartitionColumn::BundledSparseU16 {
            num_rows,
            row_indices,
            bins,
            window,
        } => {
            let mfb_goes_left = decision.eval_bin(window.most_freq_bin);
            let limit = window.total_bundle_bins;
            eval_sparse_block_scalar(
                indices,
                num_rows,
                row_indices,
                bins,
                mfb_goes_left,
                |rid, eb| {
                    if eb == 0 {
                        return Err(PartitionEvalError::ZeroBundledSparseBin(rid));
                    }
                    if eb >= limit {
                        return Err(PartitionEvalError::InvalidBin { bin: eb, limit });
                    }
                    Ok(decision.eval_bin(window.decode_bin(eb)))
                },
            )
        }
    }
}

/// Pass-2 bitmap-driven compression scatter (`left_bits`: `bit == 1` => LEFT) into `dst`.
#[inline]
pub(crate) fn compress_block_dispatch(
    indices: &[u32],
    words: &[u64; 8],
    block_left: usize,
    dst: &mut ScatterCursor<'_>,
    backend: ResolvedPartitionBackend,
) {
    match backend {
        #[cfg(target_arch = "x86_64")]
        ResolvedPartitionBackend::Avx512 => {
            compress_block_from_bitmap_avx512(indices, words, block_left, dst);
        }
        #[cfg(target_arch = "x86_64")]
        ResolvedPartitionBackend::Avx2 => {
            compress_block_from_bitmap_avx2(indices, words, block_left, dst);
        }
        ResolvedPartitionBackend::Scalar => {
            compress_block_from_bitmap_scalar(indices, words, block_left, dst);
        }
    }
}

#[inline]
fn store_decision_block(slot: &CacheLineAligned<[AtomicU64; 8]>, words: &[u64; 8]) {
    for (dst, &w) in slot.value.iter().zip(words.iter()) {
        dst.store(w, Ordering::Relaxed);
    }
}

#[inline]
fn load_decision_block(slot: &CacheLineAligned<[AtomicU64; 8]>) -> [u64; 8] {
    let mut words = [0u64; 8];
    for (dst, src) in words.iter_mut().zip(slot.value.iter()) {
        *dst = src.load(Ordering::Relaxed);
    }
    words
}

/// Moves partitioned `scratch[range]` into `active[range]`, using O(1) ping-pong swap on full
/// root splits and parallel disjoint slice copy-back on leaf subranges.
fn parallel_copy_back(indices: &mut DoubleIndexBuf, range: NodeRange, pool: &ThreadPool) {
    if range.start == 0 && range.len == indices.len() {
        indices.swap();
        return;
    }

    let parts = pool
        .num_threads()
        .min(MAX_SCATTER_SLOTS)
        .min(range.len.div_ceil(4096).max(1));

    if parts <= 1 {
        let (active_all, scratch_all) = indices.both_mut();
        active_all[range.as_range()].copy_from_slice(&scratch_all[range.as_range()]);
        return;
    }

    let (active_all, scratch_all) = indices.both_mut();
    let mut rem_dst = &mut active_all[range.as_range()];
    let mut rem_src = &scratch_all[range.as_range()];

    let slots: [CacheLineAligned<Mutex<Option<CopyBackSlot<'_>>>>; MAX_SCATTER_SLOTS] =
        [const { CacheLineAligned::new(Mutex::new(None)) }; MAX_SCATTER_SLOTS];

    let base = range.len / parts;
    let rem = range.len % parts;
    for (t, slot) in slots.iter().take(parts).enumerate() {
        let take = base + usize::from(t < rem);
        let (my_dst, rest_dst) = rem_dst.split_at_mut(take);
        let (my_src, rest_src) = rem_src.split_at(take);
        rem_dst = rest_dst;
        rem_src = rest_src;
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(CopyBackSlot {
            dst: my_dst,
            src: my_src,
        });
    }

    pool.broadcast(|tid, _| {
        if tid < parts
            && let Some(copy_slot) = slots[tid].lock().unwrap_or_else(|e| e.into_inner()).take()
        {
            copy_slot.dst.copy_from_slice(copy_slot.src);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::partition::SplitKind;
    use crate::rng::Xoshiro256PlusPlus;

    fn make_dense_bins(n: usize, num_bins: u16, seed: u64) -> Vec<u8> {
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        (0..n)
            .map(|_| rng.next_usize_below(usize::from(num_bins)) as u8)
            .collect()
    }

    fn expand_sparse_u8(
        num_rows: usize,
        row_indices: &[u32],
        bins: &[u8],
        most_freq_bin: u8,
    ) -> Vec<u8> {
        let mut dense = vec![most_freq_bin; num_rows];
        for (&r, &b) in row_indices.iter().zip(bins.iter()) {
            dense[r as usize] = b;
        }
        dense
    }

    fn make_sparse_u8(
        num_rows: usize,
        num_bins: u16,
        most_freq_bin: u8,
        density_denom: usize,
        seed: u64,
    ) -> (Vec<u32>, Vec<u8>) {
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        let mut row_indices = Vec::new();
        let mut bins = Vec::new();
        for r in 0..num_rows {
            if rng.next_usize_below(density_denom) == 0 {
                let mut b = rng.next_usize_below(usize::from(num_bins)) as u8;
                if b == most_freq_bin {
                    b = ((u16::from(b) + 1) % num_bins) as u8;
                }
                row_indices.push(r as u32);
                bins.push(b);
            }
        }
        (row_indices, bins)
    }

    fn make_sparse_u16(
        num_rows: usize,
        num_bins: u16,
        most_freq_bin: u16,
        density_denom: usize,
        seed: u64,
    ) -> (Vec<u32>, Vec<u16>) {
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        let mut row_indices = Vec::new();
        let mut bins = Vec::new();
        for r in 0..num_rows {
            if rng.next_usize_below(density_denom) == 0 {
                let mut b = rng.next_usize_below(usize::from(num_bins)) as u16;
                if b == most_freq_bin {
                    b = (b + 1) % num_bins;
                }
                row_indices.push(r as u32);
                bins.push(b);
            }
        }
        (row_indices, bins)
    }

    fn reference_split_u16(
        input: &[u32],
        dense_bins: &[u16],
        decision: SplitDecision<'_>,
    ) -> (Vec<u32>, Vec<u32>) {
        let mut left = Vec::new();
        let mut right = Vec::new();
        for &rid in input {
            if decision.eval_bin(dense_bins[rid as usize]) {
                left.push(rid);
            } else {
                right.push(rid);
            }
        }
        (left, right)
    }

    fn shuffle_u32(slice: &mut [u32], seed: u64) {
        let mut rng = Xoshiro256PlusPlus::from_seed(seed);
        for i in (1..slice.len()).rev() {
            let j = rng.next_usize_below(i + 1);
            slice.swap(i, j);
        }
    }

    #[test]
    fn split_decision_build_u8_lut_matches_eval_bin_exhaustively() {
        let thresholds = [0u16, 1, 62, 63, 64, 65, 127, 128, 191, 192, 254, 255];
        let missing_opts = [None, Some(0u16), Some(63), Some(64), Some(127), Some(255)];

        for th in thresholds {
            for mb in missing_opts {
                for default_left in [false, true] {
                    let dec = SplitDecision {
                        kind: SplitKind::Numerical { threshold: th },
                        missing_bin: mb,
                        default_left,
                    };
                    let lut = dec.build_u8_lut();
                    for b in 0u16..=255 {
                        let lut_val = ((lut[(b >> 6) as usize] >> (b & 63)) & 1) != 0;
                        assert_eq!(
                            lut_val,
                            dec.eval_bin(b),
                            "numerical lut mismatch for th={th} mb={mb:?} dl={default_left} b={b}"
                        );
                    }
                }
            }
        }

        let bitsets: [&[u64]; 5] = [
            &[],
            &[0xAAAA_AAAA_AAAA_AAAA],
            &[u64::MAX, 0],
            &[
                0x0123_4567_89AB_CDEF,
                0xFEDC_BA98_7654_3210,
                0x5555_5555_5555_5555,
                0xAAAA_AAAA_AAAA_AAAA,
            ],
            &[u64::MAX; 4],
        ];
        for bs in bitsets {
            for mb in missing_opts {
                for default_left in [false, true] {
                    let dec = SplitDecision {
                        kind: SplitKind::CategoricalBitset { left_bitset: bs },
                        missing_bin: mb,
                        default_left,
                    };
                    let lut = dec.build_u8_lut();
                    for b in 0u16..=255 {
                        let lut_val = ((lut[(b >> 6) as usize] >> (b & 63)) & 1) != 0;
                        assert_eq!(
                            lut_val,
                            dec.eval_bin(b),
                            "categorical lut mismatch for len={} mb={mb:?} dl={default_left} b={b}",
                            bs.len()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn validation_rejects_invalid_configs_columns_ranges_and_decisions() {
        assert!(matches!(
            DataPartition::try_new(0, 1),
            Err(ArborError::InvalidConfig {
                field: "num_rows",
                ..
            })
        ));
        assert!(matches!(
            DataPartition::try_new(16, 0),
            Err(ArborError::InvalidConfig {
                field: "max_threads",
                ..
            })
        ));
        assert!(matches!(
            DataPartition::try_new(16, MAX_POOL_THREADS + 1),
            Err(ArborError::InvalidConfig {
                field: "max_threads",
                ..
            })
        ));

        let mut part = DataPartition::try_new(16, 2).unwrap();
        assert_eq!(part.num_rows(), 16);
        assert_eq!(part.max_threads(), 2);
        assert_eq!(part.root_range(), NodeRange::new(0, 16));
        assert_eq!(part.backend(), PartitionBackend::Auto);

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let mut idx16 = DoubleIndexBuf::try_new(16).unwrap();
        let mut idx8 = DoubleIndexBuf::try_new(8).unwrap();
        let bins16 = vec![0u8; 16];
        let col16 = PartitionColumn::DenseU8 {
            bins: &bins16,
            num_bins: 4,
        };
        let dec = SplitDecision {
            kind: SplitKind::Numerical { threshold: 1 },
            missing_bin: None,
            default_left: false,
        };
        let det = DeterminismConfig::default();

        // Shape mismatches on indices, column, and pool thread count.
        assert!(matches!(
            part.split(&mut idx8, NodeRange::new(0, 8), col16, dec, &det, &pool1),
            Err(ArborError::ShapeMismatch {
                context: "DataPartition::indices",
                ..
            })
        ));
        assert!(matches!(
            part.split(
                &mut idx16,
                NodeRange::new(0, 16),
                PartitionColumn::Trivial { num_rows: 8 },
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 0 },
                    missing_bin: None,
                    default_left: false,
                },
                &det,
                &pool1
            ),
            Err(ArborError::ShapeMismatch {
                context: "DataPartition::column",
                ..
            })
        ));
        assert!(matches!(
            part.split(&mut idx16, NodeRange::new(0, 16), col16, dec, &det, &pool4),
            Err(ArborError::ShapeMismatch {
                context: "DataPartition::pool",
                ..
            })
        ));

        // NodeRange overflow & out-of-bounds.
        assert!(matches!(
            part.split(
                &mut idx16,
                NodeRange::new(usize::MAX, 1),
                col16,
                dec,
                &det,
                &pool1
            ),
            Err(ArborError::InvalidData {
                context: "NodeRange",
                ..
            })
        ));
        assert!(matches!(
            part.split(&mut idx16, NodeRange::new(10, 7), col16, dec, &det, &pool1),
            Err(ArborError::InvalidData {
                context: "NodeRange",
                ..
            })
        ));

        // Invalid SplitDecision thresholds & missing_bin.
        assert!(matches!(
            part.split(
                &mut idx16,
                NodeRange::new(0, 16),
                col16,
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 4 },
                    missing_bin: None,
                    default_left: false,
                },
                &det,
                &pool1
            ),
            Err(ArborError::InvalidData {
                context: "SplitDecision::validate",
                ..
            })
        ));
        assert!(matches!(
            part.split(
                &mut idx16,
                NodeRange::new(0, 16),
                col16,
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 1 },
                    missing_bin: Some(4),
                    default_left: true,
                },
                &det,
                &pool1
            ),
            Err(ArborError::InvalidData {
                context: "SplitDecision::validate",
                ..
            })
        ));

        // Invalid PartitionColumn invariants.
        assert!(matches!(
            PartitionColumn::DenseU8 {
                bins: &bins16,
                num_bins: 257,
            }
            .validate(),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            PartitionColumn::SparseU8 {
                num_rows: 16,
                num_bins: 4,
                row_indices: &[0, 2],
                bins: &[1],
                most_freq_bin: 0,
            }
            .validate(),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            PartitionColumn::SparseU8 {
                num_rows: 16,
                num_bins: 4,
                row_indices: &[0, 16],
                bins: &[1, 2],
                most_freq_bin: 0,
            }
            .validate(),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            PartitionColumn::SparseU16 {
                num_rows: 16,
                num_bins: 0,
                row_indices: &[],
                bins: &[],
                most_freq_bin: 0,
            }
            .validate(),
            Err(ArborError::InvalidData { .. })
        ));

        // Empty NodeRange short-circuits cleanly.
        let (l, r) = part
            .split(&mut idx16, NodeRange::new(5, 0), col16, dec, &det, &pool1)
            .unwrap();
        assert_eq!(l, NodeRange::new(5, 0));
        assert_eq!(r, NodeRange::new(5, 0));
        assert!(l.is_empty());

        // Trivial column routes all-left or all-right without reordering.
        let trivial = PartitionColumn::Trivial { num_rows: 16 };
        let (tl, tr) = part
            .split(
                &mut idx16,
                NodeRange::new(2, 10),
                trivial,
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 0 },
                    missing_bin: None,
                    default_left: false,
                },
                &det,
                &pool1,
            )
            .unwrap();
        assert_eq!(tl, NodeRange::new(2, 10));
        assert_eq!(tr, NodeRange::new(12, 0));

        let (tl2, tr2) = part
            .split(
                &mut idx16,
                NodeRange::new(2, 10),
                trivial,
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 0 },
                    missing_bin: Some(0),
                    default_left: false,
                },
                &det,
                &pool1,
            )
            .unwrap();
        assert_eq!(tl2, NodeRange::new(2, 0));
        assert_eq!(tr2, NodeRange::new(2, 10));

        // On targets without AVX2 (including Miri), requesting explicit Avx2 returns InvalidConfig.
        if !is_avx2_available() {
            part.set_backend(PartitionBackend::Avx2);
            assert!(matches!(
                part.split(&mut idx16, NodeRange::new(0, 16), col16, dec, &det, &pool1),
                Err(ArborError::InvalidConfig {
                    field: "backend",
                    ..
                })
            ));
        }
    }

    // T12: Differential AVX2 vs Scalar equivalence across all tail lengths, unaligned offsets,
    // numerical extreme thresholds, missing routing (including `missing_bin <= threshold && !default_left`),
    // and categorical bitsets (empty, full, short, alternating, multi-word).
    #[test]
    fn t12_avx2_vs_scalar_differential_equivalence_all_lengths_and_offsets() {
        let total_rows: usize = if cfg!(miri) { 515 + 64 } else { 1025 + 64 };
        let bins = make_dense_bins(total_rows, 256, 0x1234_5678_9ABC_DEF0);
        let col = PartitionColumn::DenseU8 {
            bins: &bins,
            num_bins: 256,
        };

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let det_serial = DeterminismConfig {
            seed: 1,
            deterministic: true,
            deterministic_row_block_size: 2048,
        };
        let det_par = DeterminismConfig {
            seed: 1,
            deterministic: true,
            deterministic_row_block_size: 32,
        };

        let second_backend = if is_avx2_available() {
            PartitionBackend::Avx2
        } else {
            PartitionBackend::Auto
        };
        let mut scalar_part = DataPartition::try_new(total_rows, 4)
            .unwrap()
            .with_backend(PartitionBackend::Scalar);
        let mut simd_part = DataPartition::try_new(total_rows, 4)
            .unwrap()
            .with_backend(second_backend);

        // Sweep every tail length (0..=1025 on native, 0..=129 + 511..=515 under Miri) with
        // unaligned `NodeRange::start` offsets in `0..=63`.
        let lengths: Vec<usize> = if cfg!(miri) {
            (0..=129).chain(511..=515).collect()
        } else {
            (0..=1025).collect()
        };

        let num_decisions = [
            SplitDecision {
                kind: SplitKind::Numerical { threshold: 0 },
                missing_bin: None,
                default_left: false,
            },
            SplitDecision {
                kind: SplitKind::Numerical { threshold: 127 },
                missing_bin: Some(255),
                default_left: true,
            },
            SplitDecision {
                kind: SplitKind::Numerical { threshold: 127 },
                missing_bin: Some(0),
                default_left: false, // missing_bin <= threshold && !default_left
            },
            SplitDecision {
                kind: SplitKind::Numerical { threshold: 127 },
                missing_bin: Some(127),
                default_left: false, // missing_bin == threshold && !default_left
            },
            SplitDecision {
                kind: SplitKind::Numerical { threshold: 254 },
                missing_bin: Some(255),
                default_left: false,
            },
            SplitDecision {
                kind: SplitKind::Numerical { threshold: 255 },
                missing_bin: Some(255),
                default_left: false,
            },
        ];

        let mut base_indices = DoubleIndexBuf::try_new(total_rows).unwrap();
        shuffle_u32(base_indices.active_mut(), 0xCAFE_BABE);

        for (step, &len) in lengths.iter().enumerate() {
            let start = step % 64;
            let range = NodeRange::new(start, len);
            let dec = num_decisions[step % num_decisions.len()];

            let mut idx_scalar = base_indices.clone();
            let mut idx_simd = base_indices.clone();

            let (sl, sr) = scalar_part
                .split(&mut idx_scalar, range, col, dec, &det_serial, &pool1)
                .unwrap();
            let (al, ar) = simd_part
                .split(&mut idx_simd, range, col, dec, &det_serial, &pool1)
                .unwrap();

            assert_eq!(sl, al, "left range mismatch for start={start} len={len}");
            assert_eq!(sr, ar, "right range mismatch for start={start} len={len}");
            assert_eq!(
                idx_scalar.active(),
                idx_simd.active(),
                "serial active mismatch for start={start} len={len}"
            );
            // Sibling slices outside `range` must remain completely untouched.
            assert_eq!(&idx_simd.active()[..start], &base_indices.active()[..start]);
            assert_eq!(
                &idx_simd.active()[start + len..],
                &base_indices.active()[start + len..]
            );
        }

        // Exhaustive matrix over numerical thresholds/missing/default_left + categorical bitsets,
        // testing BOTH serial 1T and parallel 4T Pass-1 + Pass-2 paths.
        let matrix_rows = if cfg!(miri) { 520 } else { 1031 };
        let matrix_bins = make_dense_bins(matrix_rows, 256, 0xFACE_FEED);
        let matrix_col = PartitionColumn::DenseU8 {
            bins: &matrix_bins,
            num_bins: 256,
        };
        let mut s_part = DataPartition::try_new(matrix_rows, 4)
            .unwrap()
            .with_backend(PartitionBackend::Scalar);
        let mut a_part = DataPartition::try_new(matrix_rows, 4)
            .unwrap()
            .with_backend(second_backend);

        let mut matrix_base = DoubleIndexBuf::try_new(matrix_rows).unwrap();
        shuffle_u32(matrix_base.active_mut(), 0x1122_3344);

        let thresholds = if cfg!(miri) {
            &[0u16, 127, 255][..]
        } else {
            &[0u16, 1, 127, 254, 255][..]
        };
        let missing_opts = if cfg!(miri) {
            &[None, Some(255u16), Some(0)][..]
        } else {
            &[None, Some(255u16), Some(0), Some(127)][..]
        };

        let subrange = NodeRange::new(7, matrix_rows - 13);
        for &th in thresholds {
            for &mb in missing_opts {
                for default_left in [false, true] {
                    let dec = SplitDecision {
                        kind: SplitKind::Numerical { threshold: th },
                        missing_bin: mb,
                        default_left,
                    };
                    let mut idx_s = matrix_base.clone();
                    let mut idx_a1 = matrix_base.clone();
                    let mut idx_a4 = matrix_base.clone();

                    let res_s = s_part
                        .split(&mut idx_s, subrange, matrix_col, dec, &det_serial, &pool1)
                        .unwrap();
                    let res_a1 = a_part
                        .split(&mut idx_a1, subrange, matrix_col, dec, &det_serial, &pool1)
                        .unwrap();
                    let res_a4 = a_part
                        .split(&mut idx_a4, subrange, matrix_col, dec, &det_par, &pool4)
                        .unwrap();

                    assert_eq!(res_s, res_a1);
                    assert_eq!(res_s, res_a4);
                    assert_eq!(idx_s.active(), idx_a1.active());
                    assert_eq!(idx_s.active(), idx_a4.active());
                }
            }
        }

        // Categorical bitsets: empty, full, alternating, short slice (len = 1 with bins >= 64),
        // multi-word [u64; 4], and extreme skewed counts (1 left element out of 1031) to stress
        // exact-length Pass-2 AVX2 tail staging!
        let short_bs = [0x5555_5555_5555_5555u64];
        let alt_bs = [
            0xAAAA_AAAA_AAAA_AAAAu64,
            0x5555_5555_5555_5555,
            0x0F0F_0F0F_0F0F_0F0F,
            0xF0F0_F0F0_F0F0_F0F0,
        ];
        let full_bs = [u64::MAX; 4];
        let single_bit_bs = [1u64];
        let cat_bitsets: [&[u64]; 5] = [&[], &full_bs, &alt_bs, &short_bs, &single_bit_bs];

        for &bs in &cat_bitsets {
            for &mb in &[None, Some(255u16), Some(0)] {
                for default_left in [false, true] {
                    let dec = SplitDecision {
                        kind: SplitKind::CategoricalBitset { left_bitset: bs },
                        missing_bin: mb,
                        default_left,
                    };
                    let mut idx_s = matrix_base.clone();
                    let mut idx_a1 = matrix_base.clone();
                    let mut idx_a4 = matrix_base.clone();

                    let res_s = s_part
                        .split(&mut idx_s, subrange, matrix_col, dec, &det_serial, &pool1)
                        .unwrap();
                    let res_a1 = a_part
                        .split(&mut idx_a1, subrange, matrix_col, dec, &det_serial, &pool1)
                        .unwrap();
                    let res_a4 = a_part
                        .split(&mut idx_a4, subrange, matrix_col, dec, &det_par, &pool4)
                        .unwrap();

                    assert_eq!(res_s, res_a1);
                    assert_eq!(res_s, res_a4);
                    assert_eq!(idx_s.active(), idx_a1.active());
                    assert_eq!(idx_s.active(), idx_a4.active());
                }
            }
        }

        // Skewed exact-quota Pass-2 tail test: 0..=17 left elements (and 0..=17 right elements)
        // across multi-block 4T splits to exercise exact tail staging in both AVX2 and scalar.
        let skew_rows = if cfg!(miri) { 520 } else { 1033 };
        let mut skew_scalar = DataPartition::try_new(skew_rows, 4)
            .unwrap()
            .with_backend(PartitionBackend::Scalar);
        let mut skew_simd = DataPartition::try_new(skew_rows, 4)
            .unwrap()
            .with_backend(second_backend);
        let skew_counts: Vec<usize> = if cfg!(miri) {
            vec![0, 1, 7, 8, 9, skew_rows - 1, skew_rows]
        } else {
            (0..=17).chain((skew_rows - 17)..=skew_rows).collect()
        };
        let dec_zero = SplitDecision {
            kind: SplitKind::Numerical { threshold: 0 },
            missing_bin: None,
            default_left: false,
        };
        for left_cnt in skew_counts {
            let mut skew_bins = vec![1u8; skew_rows];
            // Spread the `left_cnt` zero bins across blocks and within 8-row lanes.
            for k in 0..left_cnt {
                let pos = (k * 37 + 3) % skew_rows;
                let mut cur = pos;
                while skew_bins[cur] == 0 {
                    cur = (cur + 1) % skew_rows;
                }
                skew_bins[cur] = 0;
            }
            let skew_col = PartitionColumn::DenseU8 {
                bins: &skew_bins,
                num_bins: 2,
            };
            let mut idx_s = DoubleIndexBuf::try_new(skew_rows).unwrap();
            let mut idx_a = DoubleIndexBuf::try_new(skew_rows).unwrap();
            let (sl, sr) = skew_scalar
                .split(
                    &mut idx_s,
                    NodeRange::new(0, skew_rows),
                    skew_col,
                    dec_zero,
                    &det_par,
                    &pool4,
                )
                .unwrap();
            let (al, ar) = skew_simd
                .split(
                    &mut idx_a,
                    NodeRange::new(0, skew_rows),
                    skew_col,
                    dec_zero,
                    &det_par,
                    &pool4,
                )
                .unwrap();
            assert_eq!(sl.len, left_cnt);
            assert_eq!(sl, al);
            assert_eq!(sr, ar);
            assert_eq!(idx_s.active(), idx_a.active());
        }
    }

    // T13: SparseU8 & SparseU16 differential parity vs expanded dense oracle across
    // `lo == hi` omitted bypass, `m * 16 < k` galloping, `m * 16 >= k` linear merge,
    // `most_freq_bin == missing_bin`, duplicate sorted indices, and unsorted/shuffled indices.
    #[test]
    fn t13_sparse_u8_and_u16_differential_parity_sorted_and_unsorted() {
        let num_rows = if cfg!(miri) { 600 } else { 4096 };
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let det_serial = DeterminismConfig {
            seed: 7,
            deterministic: true,
            deterministic_row_block_size: 8192,
        };
        let det_par = DeterminismConfig {
            seed: 7,
            deterministic: true,
            deterministic_row_block_size: 32,
        };
        let mut part = DataPartition::try_new(num_rows, 4).unwrap();

        // 1) SparseU8: empty, ultra-sparse (galloping + omitted subrange), moderate-sparse (merge).
        let (ultra_idx, ultra_bins) = make_sparse_u8(num_rows, 64, 5, 100, 101);
        let (mod_idx, mod_bins) = make_sparse_u8(num_rows, 64, 63, 4, 202); // mfb == missing_bin
        let gap_idx = vec![0u32, (num_rows - 1) as u32];
        let gap_bins = vec![7u8, 12u8];

        struct SparseU8Case<'a> {
            row_indices: &'a [u32],
            bins: &'a [u8],
            most_freq_bin: u8,
            missing_bin: Option<u16>,
        }

        let sparse_u8_cases = [
            SparseU8Case {
                row_indices: &[],
                bins: &[],
                most_freq_bin: 0,
                missing_bin: None,
            },
            SparseU8Case {
                row_indices: &gap_idx,
                bins: &gap_bins,
                most_freq_bin: 3,
                missing_bin: None,
            }, // middle subrange hits `lo == hi`
            SparseU8Case {
                row_indices: &ultra_idx,
                bins: &ultra_bins,
                most_freq_bin: 5,
                missing_bin: Some(63),
            },
            SparseU8Case {
                row_indices: &mod_idx,
                bins: &mod_bins,
                most_freq_bin: 63,
                missing_bin: Some(63),
            }, // most_freq_bin == missing_bin
        ];

        for case in &sparse_u8_cases {
            let sp_idx = case.row_indices;
            let sp_bins = case.bins;
            let mfb = case.most_freq_bin;
            let mb = case.missing_bin;
            let dense_u8 = expand_sparse_u8(num_rows, sp_idx, sp_bins, mfb);
            let dense_col = PartitionColumn::DenseU8 {
                bins: &dense_u8,
                num_bins: 64,
            };
            let sparse_col = PartitionColumn::SparseU8 {
                num_rows,
                num_bins: 64,
                row_indices: sp_idx,
                bins: sp_bins,
                most_freq_bin: mfb,
            };

            let decisions = [
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 2 },
                    missing_bin: mb,
                    default_left: false,
                },
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 10 },
                    missing_bin: mb,
                    default_left: true,
                },
                SplitDecision {
                    kind: SplitKind::CategoricalBitset {
                        left_bitset: &[0x5555_5555_5555_5555],
                    },
                    missing_bin: mb,
                    default_left: true,
                },
            ];

            for dec in decisions {
                for mode in 0..4usize {
                    let mut base = DoubleIndexBuf::try_new(num_rows).unwrap();
                    let range = match mode {
                        0 => NodeRange::new(0, num_rows),       // sorted full
                        1 => NodeRange::new(10, num_rows - 20), // sorted subrange (hits lo==hi on gap!)
                        2 => {
                            // Sorted with duplicates (bagging/bootstrap pattern).
                            for (i, slot) in base.active_mut().iter_mut().enumerate() {
                                *slot = ((i / 2) * 2) as u32;
                            }
                            NodeRange::new(5, num_rows - 15)
                        }
                        _ => {
                            // Shuffled/unsorted indices! Must NEVER silently misclassify like LightGBM!
                            shuffle_u32(base.active_mut(), 0xDEAD_BEEF ^ (mode as u64));
                            NodeRange::new(3, num_rows - 9)
                        }
                    };

                    let mut idx_dense = base.clone();
                    let mut idx_sp1 = base.clone();
                    let mut idx_sp4 = base.clone();

                    let res_d = part
                        .split(&mut idx_dense, range, dense_col, dec, &det_serial, &pool1)
                        .unwrap();
                    let res_s1 = part
                        .split(&mut idx_sp1, range, sparse_col, dec, &det_serial, &pool1)
                        .unwrap();
                    let res_s4 = part
                        .split(&mut idx_sp4, range, sparse_col, dec, &det_par, &pool4)
                        .unwrap();

                    assert_eq!(res_d, res_s1);
                    assert_eq!(res_d, res_s4);
                    assert_eq!(idx_dense.active(), idx_sp1.active());
                    assert_eq!(idx_dense.active(), idx_sp4.active());
                }
            }
        }

        // 2) SparseU16 with > 256 bins (`num_bins = 1024`), numerical & multi-word categorical.
        let (sp16_idx, sp16_bins) = make_sparse_u16(num_rows, 1024, 512, 12, 303);
        let mut dense16 = vec![512u16; num_rows];
        for (&r, &b) in sp16_idx.iter().zip(sp16_bins.iter()) {
            dense16[r as usize] = b;
        }
        let sp16_col = PartitionColumn::SparseU16 {
            num_rows,
            num_bins: 1024,
            row_indices: &sp16_idx,
            bins: &sp16_bins,
            most_freq_bin: 512,
        };
        let cat16_words = [0x3333_3333_3333_3333u64; 16];
        let u16_decisions = [
            SplitDecision {
                kind: SplitKind::Numerical { threshold: 511 },
                missing_bin: Some(1023),
                default_left: true,
            },
            SplitDecision {
                kind: SplitKind::Numerical { threshold: 600 },
                missing_bin: Some(1023),
                default_left: false,
            },
            SplitDecision {
                kind: SplitKind::CategoricalBitset {
                    left_bitset: &cat16_words,
                },
                missing_bin: Some(1023),
                default_left: false,
            },
        ];

        for dec in u16_decisions {
            for unsorted in [false, true] {
                let mut base = DoubleIndexBuf::try_new(num_rows).unwrap();
                if unsorted {
                    shuffle_u32(base.active_mut(), 0x9999_8888);
                }
                let range = NodeRange::new(11, num_rows - 23);
                let (exp_l, exp_r) =
                    reference_split_u16(&base.active()[range.as_range()], &dense16, dec);

                let mut idx1 = base.clone();
                let mut idx4 = base.clone();
                let (l1, r1) = part
                    .split(&mut idx1, range, sp16_col, dec, &det_serial, &pool1)
                    .unwrap();
                let (l4, r4) = part
                    .split(&mut idx4, range, sp16_col, dec, &det_par, &pool4)
                    .unwrap();

                assert_eq!(l1, l4);
                assert_eq!(r1, r4);
                assert_eq!(&idx1.active()[l1.as_range()], exp_l.as_slice());
                assert_eq!(&idx1.active()[r1.as_range()], exp_r.as_slice());
                assert_eq!(idx1.active(), idx4.active());
            }
        }
    }

    // T14: `deterministic = true` 1T vs NT bit-for-bit `DoubleIndexBuf` identity across
    // multi-level simulated tree growth (`depth = 4`, `15` internal splits).
    #[test]
    fn t14_deterministic_1t_vs_nt_bit_identical_multi_level_tree() {
        let configs: &[(usize, usize, &[usize])] = if cfg!(miri) {
            &[(600, 32, &[1, 2, 3, 4])]
        } else {
            &[
                (4096, 32, &[1, 2, 3, 4, 8, 14, 16]),
                (32_768, 2048, &[1, 2, 3, 4, 8, 14, 16]),
            ]
        };

        for &(num_rows, block_size, thread_counts) in configs {
            let dense_num = make_dense_bins(num_rows, 256, 0xA1B2_C3D4);
            let dense_cat = make_dense_bins(num_rows, 128, 0x5E6F_7081);
            let (sp8_idx, sp8_bins) = make_sparse_u8(num_rows, 64, 0, 20, 0x1020_3040);
            let (sp16_idx, sp16_bins) = make_sparse_u16(num_rows, 512, 10, 15, 0x5060_7080);

            let cat_bs = [0x0F0F_F0F0_3333_CCCCu64, 0xAAAA_5555_1234_5678];
            let det = DeterminismConfig {
                seed: 42,
                deterministic: true,
                deterministic_row_block_size: block_size,
            };

            let run_tree = |nt: usize| -> (Vec<u32>, Vec<NodeRange>) {
                let pool = ThreadPool::new(nt).unwrap();
                let mut part = DataPartition::try_new(num_rows, nt).unwrap();
                let mut indices = DoubleIndexBuf::try_new(num_rows).unwrap();
                let mut leaves = vec![part.root_range()];

                for depth in 0usize..4 {
                    let mut next_leaves = Vec::with_capacity(leaves.len() * 2);
                    for (node_idx, range) in leaves.into_iter().enumerate() {
                        let split_id = depth * 8 + node_idx;
                        let (l, r) = match split_id % 4 {
                            0 => part
                                .split(
                                    &mut indices,
                                    range,
                                    PartitionColumn::DenseU8 {
                                        bins: &dense_num,
                                        num_bins: 256,
                                    },
                                    SplitDecision {
                                        kind: SplitKind::Numerical {
                                            threshold: ((split_id * 37 + 90) % 240) as u16,
                                        },
                                        missing_bin: Some(255),
                                        default_left: split_id.is_multiple_of(2),
                                    },
                                    &det,
                                    &pool,
                                )
                                .unwrap(),
                            1 => part
                                .split(
                                    &mut indices,
                                    range,
                                    PartitionColumn::DenseU8 {
                                        bins: &dense_cat,
                                        num_bins: 128,
                                    },
                                    SplitDecision {
                                        kind: SplitKind::CategoricalBitset {
                                            left_bitset: &cat_bs,
                                        },
                                        missing_bin: Some(127),
                                        default_left: split_id.is_multiple_of(3),
                                    },
                                    &det,
                                    &pool,
                                )
                                .unwrap(),
                            2 => part
                                .split(
                                    &mut indices,
                                    range,
                                    PartitionColumn::SparseU8 {
                                        num_rows,
                                        num_bins: 64,
                                        row_indices: &sp8_idx,
                                        bins: &sp8_bins,
                                        most_freq_bin: 0,
                                    },
                                    SplitDecision {
                                        kind: SplitKind::Numerical {
                                            threshold: ((split_id * 11) % 60) as u16,
                                        },
                                        missing_bin: Some(63),
                                        default_left: true,
                                    },
                                    &det,
                                    &pool,
                                )
                                .unwrap(),
                            _ => part
                                .split(
                                    &mut indices,
                                    range,
                                    PartitionColumn::SparseU16 {
                                        num_rows,
                                        num_bins: 512,
                                        row_indices: &sp16_idx,
                                        bins: &sp16_bins,
                                        most_freq_bin: 10,
                                    },
                                    SplitDecision {
                                        kind: SplitKind::Numerical {
                                            threshold: ((split_id * 43 + 5) % 500) as u16,
                                        },
                                        missing_bin: Some(511),
                                        default_left: false,
                                    },
                                    &det,
                                    &pool,
                                )
                                .unwrap(),
                        };
                        next_leaves.push(l);
                        next_leaves.push(r);
                    }
                    leaves = next_leaves;
                }
                (indices.active().to_vec(), leaves)
            };

            let (ref_active, ref_leaves) = run_tree(thread_counts[0]);
            // Verify permutation integrity: every sample 0..num_rows appears exactly once.
            let mut sorted_check = ref_active.clone();
            sorted_check.sort_unstable();
            assert_eq!(
                sorted_check,
                (0..num_rows as u32).collect::<Vec<u32>>(),
                "1T tree lost or duplicated sample indices"
            );

            for &nt in &thread_counts[1..] {
                let (nt_active, nt_leaves) = run_tree(nt);
                assert_eq!(
                    ref_leaves, nt_leaves,
                    "leaf NodeRanges diverged for num_rows={num_rows} block_size={block_size} nt={nt}"
                );
                assert_eq!(
                    ref_active, nt_active,
                    "indices.active() was not bit-identical for num_rows={num_rows} block_size={block_size} nt={nt}"
                );
            }
        }
    }

    // T15: `deterministic = false` multiset & predicate exactness (including both full-root
    // `indices.swap()` and non-root subrange `parallel_copy_back` above `FAST_SERIAL_THRESHOLD`).
    #[test]
    fn t15_fast_nondeterministic_multiset_and_predicate_exactness() {
        let num_rows = if cfg!(miri) { 600 } else { 131_072 };
        let thread_counts: &[usize] = if cfg!(miri) {
            &[1, 2, 4]
        } else {
            &[1, 2, 4, 14, 16]
        };

        let bins_root = make_dense_bins(num_rows, 256, 0x7777_1111);
        let bins_child = make_dense_bins(num_rows, 256, 0x8888_2222);
        let (sp_idx, sp_bins) = make_sparse_u8(num_rows, 64, 0, 16, 0x9999_3333);
        let sp_dense = expand_sparse_u8(num_rows, &sp_idx, &sp_bins, 0);

        let dec_root = SplitDecision {
            kind: SplitKind::Numerical { threshold: 150 },
            missing_bin: Some(255),
            default_left: true,
        };
        let dec_child = SplitDecision {
            kind: SplitKind::CategoricalBitset {
                left_bitset: &[0xAAAA_5555_AAAA_5555, 0xF0F0_0F0F_F0F0_0F0F],
            },
            missing_bin: Some(255),
            default_left: false,
        };
        let dec_sparse = SplitDecision {
            kind: SplitKind::Numerical { threshold: 10 },
            missing_bin: Some(63),
            default_left: false,
        };
        let fast = DeterminismConfig {
            seed: 99,
            deterministic: false,
            deterministic_row_block_size: 2048,
        };

        for &nt in thread_counts {
            let pool = ThreadPool::new(nt).unwrap();
            let mut part = DataPartition::try_new(num_rows, nt).unwrap();
            let mut indices = DoubleIndexBuf::try_new(num_rows).unwrap();

            // Root split (`indices.swap()` path when parallel).
            let (rl, rr) = part
                .split(
                    &mut indices,
                    part.root_range(),
                    PartitionColumn::DenseU8 {
                        bins: &bins_root,
                        num_bins: 256,
                    },
                    dec_root,
                    &fast,
                    &pool,
                )
                .unwrap();
            assert_eq!(rl.start, 0);
            assert_eq!(rl.len + rr.len, num_rows);
            assert_eq!(rr.start, rl.len);

            for &rid in &indices.active()[rl.as_range()] {
                assert!(dec_root.eval_bin(u16::from(bins_root[rid as usize])));
            }
            for &rid in &indices.active()[rr.as_range()] {
                assert!(!dec_root.eval_bin(u16::from(bins_root[rid as usize])));
            }

            // Left child split (`parallel_copy_back` non-root subrange path, > FAST_SERIAL_THRESHOLD).
            let (ll, lr) = part
                .split(
                    &mut indices,
                    rl,
                    PartitionColumn::DenseU8 {
                        bins: &bins_child,
                        num_bins: 256,
                    },
                    dec_child,
                    &fast,
                    &pool,
                )
                .unwrap();
            assert_eq!(ll.len + lr.len, rl.len);

            // Right child split on SparseU8 (now unsorted after fast parallel root split!).
            let (r_sp_l, r_sp_r) = part
                .split(
                    &mut indices,
                    rr,
                    PartitionColumn::SparseU8 {
                        num_rows,
                        num_bins: 64,
                        row_indices: &sp_idx,
                        bins: &sp_bins,
                        most_freq_bin: 0,
                    },
                    dec_sparse,
                    &fast,
                    &pool,
                )
                .unwrap();
            assert_eq!(r_sp_l.len + r_sp_r.len, rr.len);

            for &rid in &indices.active()[ll.as_range()] {
                assert!(dec_root.eval_bin(u16::from(bins_root[rid as usize])));
                assert!(dec_child.eval_bin(u16::from(bins_child[rid as usize])));
            }
            for &rid in &indices.active()[lr.as_range()] {
                assert!(dec_root.eval_bin(u16::from(bins_root[rid as usize])));
                assert!(!dec_child.eval_bin(u16::from(bins_child[rid as usize])));
            }
            for &rid in &indices.active()[r_sp_l.as_range()] {
                assert!(!dec_root.eval_bin(u16::from(bins_root[rid as usize])));
                assert!(dec_sparse.eval_bin(u16::from(sp_dense[rid as usize])));
            }
            for &rid in &indices.active()[r_sp_r.as_range()] {
                assert!(!dec_root.eval_bin(u16::from(bins_root[rid as usize])));
                assert!(!dec_sparse.eval_bin(u16::from(sp_dense[rid as usize])));
            }

            // Exact multiset conservation across all 4 leaves.
            let mut all = indices.active().to_vec();
            all.sort_unstable();
            assert_eq!(all, (0..num_rows as u32).collect::<Vec<u32>>());
        }
    }

    // T16: Adversarial OOB `DoubleIndexBuf::active_mut()` soundness verification across
    // every SIMD lane 0..8, tail positions, multi-thread Pass-1 blocks, Dense, Sparse, and Trivial.
    #[test]
    fn t16_adversarial_oob_indices_rejected_cleanly_without_ub() {
        let num_rows = if cfg!(miri) { 141 } else { 1037 };
        let bins = make_dense_bins(num_rows, 256, 0xABCD_EF01);
        let sp_idx = vec![0u32, (num_rows - 1) as u32];
        let sp_bins = vec![1u8, 2u8];
        let sp16_bins = vec![10u16, 300u16];

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let det_serial = DeterminismConfig {
            seed: 1,
            deterministic: true,
            deterministic_row_block_size: 4096,
        };
        let det_par = DeterminismConfig {
            seed: 1,
            deterministic: true,
            deterministic_row_block_size: 32,
        };
        let fast_par = DeterminismConfig {
            seed: 1,
            deterministic: false,
            deterministic_row_block_size: 2048,
        };

        let backends: Vec<PartitionBackend> = if is_avx2_available() {
            vec![PartitionBackend::Scalar, PartitionBackend::Avx2]
        } else {
            vec![PartitionBackend::Scalar, PartitionBackend::Auto]
        };

        let num_dec = SplitDecision {
            kind: SplitKind::Numerical { threshold: 127 },
            missing_bin: Some(255),
            default_left: true,
        };
        let cat_dec = SplitDecision {
            kind: SplitKind::CategoricalBitset {
                left_bitset: &[0xAAAA_AAAA_AAAA_AAAA; 4],
            },
            missing_bin: Some(255),
            default_left: false,
        };
        let trivial_dec = SplitDecision {
            kind: SplitKind::Numerical { threshold: 0 },
            missing_bin: None,
            default_left: false,
        };

        // Test every SIMD lane 0..8, middle parallel block, and every tail position.
        let mut corrupt_positions: Vec<usize> = (0..8).collect();
        corrupt_positions.push(num_rows / 2);
        for tail_off in 1..=8 {
            if num_rows >= tail_off {
                corrupt_positions.push(num_rows - tail_off);
            }
        }

        for backend in backends {
            let mut part = DataPartition::try_new(num_rows, 4)
                .unwrap()
                .with_backend(backend);
            let dense_col = PartitionColumn::DenseU8 {
                bins: &bins,
                num_bins: 256,
            };

            for &pos in &corrupt_positions {
                for bad_val in [num_rows as u32, u32::MAX] {
                    for dec in [num_dec, cat_dec] {
                        // Serial 1T path.
                        let mut idx = DoubleIndexBuf::try_new(num_rows).unwrap();
                        idx.active_mut()[pos] = bad_val;
                        let err = part.split(
                            &mut idx,
                            part.root_range(),
                            dense_col,
                            dec,
                            &det_serial,
                            &pool1,
                        );
                        assert!(
                            matches!(
                                err,
                                Err(ArborError::InvalidData {
                                    context: "DataPartition",
                                    ..
                                })
                            ),
                            "expected OOB InvalidData for backend={backend:?} pos={pos} bad={bad_val}, got {err:?}"
                        );

                        // Parallel deterministic 4T path.
                        let mut idx_p = DoubleIndexBuf::try_new(num_rows).unwrap();
                        idx_p.active_mut()[pos] = bad_val;
                        let err_p = part.split(
                            &mut idx_p,
                            part.root_range(),
                            dense_col,
                            dec,
                            &det_par,
                            &pool4,
                        );
                        assert!(matches!(
                            err_p,
                            Err(ArborError::InvalidData {
                                context: "DataPartition",
                                ..
                            })
                        ));
                    }
                }
            }
        }

        // Also test OOB rejection on Trivial, SparseU8 (including lo == hi subrange), SparseU16,
        // and fast non-deterministic parallel path!
        let mut part = DataPartition::try_new(num_rows, 4).unwrap();
        let columns: [(PartitionColumn<'_>, SplitDecision<'_>); 3] = [
            (PartitionColumn::Trivial { num_rows }, trivial_dec),
            (
                PartitionColumn::SparseU8 {
                    num_rows,
                    num_bins: 64,
                    row_indices: &sp_idx,
                    bins: &sp_bins,
                    most_freq_bin: 0,
                },
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 1 },
                    missing_bin: None,
                    default_left: false,
                },
            ),
            (
                PartitionColumn::SparseU16 {
                    num_rows,
                    num_bins: 512,
                    row_indices: &sp_idx,
                    bins: &sp16_bins,
                    most_freq_bin: 0,
                },
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 20 },
                    missing_bin: None,
                    default_left: false,
                },
            ),
        ];

        for (col, dec) in columns {
            let mut idx = DoubleIndexBuf::try_new(num_rows).unwrap();
            idx.active_mut()[15] = num_rows as u32;
            let err = part.split(
                &mut idx,
                NodeRange::new(10, num_rows - 20),
                col,
                dec,
                &det_par,
                &pool4,
            );
            assert!(matches!(
                err,
                Err(ArborError::InvalidData {
                    context: "DataPartition",
                    ..
                })
            ));
        }

        // Fast parallel path OOB rejection (`range.len > FAST_SERIAL_THRESHOLD`).
        let fast_rows = FAST_SERIAL_THRESHOLD + 128;
        let fast_bins = make_dense_bins(fast_rows, 16, 0x55AA);
        let mut fast_part = DataPartition::try_new(fast_rows, 4).unwrap();
        let mut fast_idx = DoubleIndexBuf::try_new(fast_rows).unwrap();
        fast_idx.active_mut()[fast_rows - 3] = u32::MAX;
        let err_fast = fast_part.split(
            &mut fast_idx,
            fast_part.root_range(),
            PartitionColumn::DenseU8 {
                bins: &fast_bins,
                num_bins: 16,
            },
            SplitDecision {
                kind: SplitKind::Numerical { threshold: 7 },
                missing_bin: None,
                default_left: false,
            },
            &fast_par,
            &pool4,
        );
        assert!(matches!(
            err_fast,
            Err(ArborError::InvalidData {
                context: "DataPartition",
                ..
            })
        ));
    }

    #[test]
    fn split_feature_enforces_exact_meta_num_bins_and_matches_split() {
        use crate::config::BinningConfig;
        use crate::dataset::RowMajorView;
        use crate::types::FeatureKind;

        const N: usize = 96;
        let mut data = Vec::with_capacity(N * 2);
        for r in 0..N {
            data.push((r % 6) as f32);
            data.push(if r % 8 == 0 {
                (r % 3) as f32 + 1.0
            } else {
                0.0
            });
        }

        let kinds = [FeatureKind::Numerical, FeatureKind::Numerical];
        let binning = BinningConfig {
            max_bin: 16,
            min_data_in_bin: 2,
            subsample_for_bin: 128,
            sparse_threshold: 0.7,
            ..BinningConfig::default()
        };
        let det = DeterminismConfig {
            seed: 9,
            deterministic: true,
            deterministic_row_block_size: 32,
        };
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();

        let (ds, _) = QuantizedDataset::from_row_major_f32(
            RowMajorView::try_new(&data, N, 2).unwrap(),
            &kinds,
            &binning,
            &det,
            &pool4,
        )
        .unwrap();

        let meta0 = ds.column_meta(0).unwrap();
        assert!(meta0.num_bins < 256);

        let mut part = DataPartition::try_new(N, 4).unwrap();
        let mut idx1 = DoubleIndexBuf::try_new(N).unwrap();
        let mut idx4 = DoubleIndexBuf::try_new(N).unwrap();

        // Out-of-bounds threshold == meta0.num_bins (< 256) MUST be rejected by split_feature!
        let bad_dec = SplitDecision {
            kind: SplitKind::Numerical {
                threshold: meta0.num_bins,
            },
            missing_bin: None,
            default_left: false,
        };
        assert!(matches!(
            part.split_feature(
                &mut idx1,
                part.root_range(),
                &ds,
                FeatureSplit::new(0, bad_dec),
                &det,
                &pool1
            ),
            Err(ArborError::InvalidData { .. })
        ));

        // Out-of-bounds feature index rejected.
        let valid_dec = SplitDecision {
            kind: SplitKind::Numerical { threshold: 2 },
            missing_bin: None,
            default_left: false,
        };
        assert!(matches!(
            part.split_feature(
                &mut idx1,
                part.root_range(),
                &ds,
                FeatureSplit::new(2, valid_dec),
                &det,
                &pool1
            ),
            Err(ArborError::InvalidData { .. })
        ));

        // Valid split_feature matches direct split and is 1T == 4T bit-identical.
        let (l1, r1) = part
            .split_feature(
                &mut idx1,
                part.root_range(),
                &ds,
                FeatureSplit::new(0, valid_dec),
                &det,
                &pool1,
            )
            .unwrap();
        let (l4, r4) = part
            .split_feature(
                &mut idx4,
                part.root_range(),
                &ds,
                FeatureSplit::new(0, valid_dec),
                &det,
                &pool4,
            )
            .unwrap();
        assert_eq!((l1, r1), (l4, r4));
        assert_eq!(idx1.active(), idx4.active());

        // Sparse feature 1 also partitions cleanly via split_feature.
        assert!(ds.column(1).unwrap().is_sparse());
        let sparse_dec = SplitDecision {
            kind: SplitKind::Numerical { threshold: 0 },
            missing_bin: None,
            default_left: false,
        };
        let (sl, sr) = part
            .split_feature(
                &mut idx4,
                part.root_range(),
                &ds,
                FeatureSplit::new(1, sparse_dec),
                &det,
                &pool4,
            )
            .unwrap();
        assert_eq!(sl.len + sr.len, N);
        for &rid in &idx4.active()[sl.as_range()] {
            assert_eq!(ds.bin_at(rid as usize, 1).unwrap(), 0);
        }
        for &rid in &idx4.active()[sr.as_range()] {
            assert!(ds.bin_at(rid as usize, 1).unwrap() > 0);
        }
    }

    #[test]
    fn m4_t05_dense_u4_u16_and_bundled_partition_scalar_avx2_and_tuning_parity() {
        // Test window validation & decode bijection.
        let win_u8 = BundledSubFeatureWindow {
            total_bundle_bins: 40,
            bin_offset: 12,
            num_bins: 10,
            most_freq_bin: 4,
        };
        assert!(win_u8.validate(256).is_ok());
        assert_eq!(win_u8.decode_bin(0), 4);
        assert_eq!(win_u8.decode_bin(11), 4);
        assert_eq!(win_u8.decode_bin(21), 4);
        let mut seen = [false; 10];
        seen[4] = true;
        for eb in 12u16..21 {
            let dec = win_u8.decode_bin(eb);
            assert!(dec < 10 && dec != 4);
            assert!(!seen[dec as usize]);
            seen[dec as usize] = true;
        }
        assert!(seen.iter().all(|&s| s));

        // Bad window rejections.
        assert!(matches!(
            BundledSubFeatureWindow {
                total_bundle_bins: 20,
                bin_offset: 0,
                num_bins: 5,
                most_freq_bin: 0,
            }
            .validate(256),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            BundledSubFeatureWindow {
                total_bundle_bins: 20,
                bin_offset: 17,
                num_bins: 5, // 17 + 4 = 21 > 20!
                most_freq_bin: 0,
            }
            .validate(256),
            Err(ArborError::InvalidData { .. })
        ));

        let win_u16 = BundledSubFeatureWindow {
            total_bundle_bins: 1_200,
            bin_offset: 300,
            num_bins: 320,
            most_freq_bin: 150,
        };
        assert!(win_u16.validate(u16::MAX).is_ok());

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let det_small = DeterminismConfig {
            seed: 42,
            deterministic: true,
            deterministic_row_block_size: 32,
        };
        let fast_cfg = DeterminismConfig {
            seed: 42,
            deterministic: false,
            deterministic_row_block_size: 2048,
        };

        let lengths: &[usize] = if cfg!(miri) {
            &[1, 7, 15, 16, 17, 73, 521]
        } else {
            &[1, 2, 3, 7, 8, 9, 15, 16, 17, 63, 64, 65, 511, 512, 533]
        };

        let backends: Vec<PartitionBackend> = if is_avx2_available() {
            vec![PartitionBackend::Scalar, PartitionBackend::Avx2]
        } else {
            vec![PartitionBackend::Scalar]
        };

        for &n in lengths {
            let mut rng = Xoshiro256PlusPlus::from_seed(0x5050 + n as u64);

            // 1. DenseU4 (15 bins + odd-tail invariant).
            let mut u4_logical = vec![0u16; n];
            let mut u4_packed = vec![0u8; n.div_ceil(2)];
            for r in 0..n {
                let b = rng.next_usize_below(15) as u8;
                u4_logical[r] = u16::from(b);
                if (r & 1) == 0 {
                    u4_packed[r >> 1] |= b;
                } else {
                    u4_packed[r >> 1] |= b << 4;
                }
            }
            let col_u4 = PartitionColumn::DenseU4 {
                num_rows: n,
                packed_bins: &u4_packed,
                num_bins: 15,
            };

            // 2. DenseU16 (512 bins).
            let u16_bins: Vec<u16> = (0..n).map(|_| rng.next_usize_below(512) as u16).collect();
            let col_u16 = PartitionColumn::DenseU16 {
                bins: &u16_bins,
                num_bins: 512,
            };

            // 3. BundledDenseU8 & BundledSparseU8 using `win_u8`.
            let mut bdu8 = vec![0u8; n];
            let mut bsu8_rows = Vec::new();
            let mut bsu8_bins = Vec::new();
            let mut bu8_logical = vec![0u16; n];
            for r in 0..n {
                let eb = if rng.next_usize_below(3) == 0 {
                    (1 + rng.next_usize_below(39)) as u8
                } else {
                    0
                };
                bdu8[r] = eb;
                if eb != 0 {
                    bsu8_rows.push(r as u32);
                    bsu8_bins.push(eb);
                }
                bu8_logical[r] = win_u8.decode_bin(u16::from(eb));
            }
            let col_bdu8 = PartitionColumn::BundledDenseU8 {
                bins: &bdu8,
                window: win_u8,
            };
            let col_bsu8 = PartitionColumn::BundledSparseU8 {
                num_rows: n,
                row_indices: &bsu8_rows,
                bins: &bsu8_bins,
                window: win_u8,
            };

            // 4. BundledDenseU16 & BundledSparseU16 using `win_u16`.
            let mut bdu16 = vec![0u16; n];
            let mut bsu16_rows = Vec::new();
            let mut bsu16_bins = Vec::new();
            let mut bu16_logical = vec![0u16; n];
            for r in 0..n {
                let eb = if rng.next_usize_below(4) == 0 {
                    (1 + rng.next_usize_below(1_199)) as u16
                } else {
                    0
                };
                bdu16[r] = eb;
                if eb != 0 {
                    bsu16_rows.push(r as u32);
                    bsu16_bins.push(eb);
                }
                bu16_logical[r] = win_u16.decode_bin(eb);
            }
            let col_bdu16 = PartitionColumn::BundledDenseU16 {
                bins: &bdu16,
                window: win_u16,
            };
            let col_bsu16 = PartitionColumn::BundledSparseU16 {
                num_rows: n,
                row_indices: &bsu16_rows,
                bins: &bsu16_bins,
                window: win_u16,
            };

            let cat_bs_u4 = [0x5A5Au64];
            let cat_bs_u16 = [0xAAAA_5555_0F0F_F0F0u64; 8];
            let decs_u4 = [
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 6 },
                    missing_bin: Some(14),
                    default_left: true,
                },
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 6 },
                    missing_bin: Some(14),
                    default_left: false,
                },
                SplitDecision {
                    kind: SplitKind::CategoricalBitset {
                        left_bitset: &cat_bs_u4,
                    },
                    missing_bin: Some(14),
                    default_left: true,
                },
            ];
            let decs_u16 = [
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 250 },
                    missing_bin: Some(511),
                    default_left: true,
                },
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 250 },
                    missing_bin: Some(511),
                    default_left: false,
                },
                SplitDecision {
                    kind: SplitKind::CategoricalBitset {
                        left_bitset: &cat_bs_u16,
                    },
                    missing_bin: Some(511),
                    default_left: false,
                },
            ];
            let decs_bu8 = [
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 4 },
                    missing_bin: Some(9),
                    default_left: true,
                },
                SplitDecision {
                    kind: SplitKind::CategoricalBitset {
                        left_bitset: &[0b10_1001_0111],
                    },
                    missing_bin: Some(9),
                    default_left: false,
                },
            ];
            let decs_bu16 = [
                SplitDecision {
                    kind: SplitKind::Numerical { threshold: 160 },
                    missing_bin: Some(319),
                    default_left: true,
                },
                SplitDecision {
                    kind: SplitKind::CategoricalBitset {
                        left_bitset: &cat_bs_u16,
                    },
                    missing_bin: Some(319),
                    default_left: false,
                },
            ];

            let mut base_order: Vec<u32> = (0..n as u32).collect();
            if n % 2 == 1 {
                shuffle_u32(&mut base_order, 0xFACE + n as u64);
            }

            let cases: Vec<(PartitionColumn<'_>, &[u16], &[SplitDecision<'_>])> = vec![
                (col_u4, &u4_logical, &decs_u4),
                (col_u16, &u16_bins, &decs_u16),
                (col_bdu8, &bu8_logical, &decs_bu8),
                (col_bsu8, &bu8_logical, &decs_bu8),
                (col_bdu16, &bu16_logical, &decs_bu16),
                (col_bsu16, &bu16_logical, &decs_bu16),
            ];

            for (col, logical, decs) in cases {
                for &dec in decs {
                    let (exp_l, exp_r) = reference_split_u16(&base_order, logical, dec);
                    let mut exp_all = exp_l.clone();
                    exp_all.extend_from_slice(&exp_r);

                    for &backend in &backends {
                        let mut part = DataPartition::try_new(n, 4).unwrap().with_backend(backend);
                        for pool in [&pool1, &pool4] {
                            let mut idx = DoubleIndexBuf::try_new(n).unwrap();
                            idx.active_mut().copy_from_slice(&base_order);
                            let (lr, rr) = part
                                .split(&mut idx, part.root_range(), col, dec, &det_small, pool)
                                .unwrap();
                            assert_eq!(lr.len, exp_l.len());
                            assert_eq!(rr.len, exp_r.len());
                            assert_eq!(idx.active(), exp_all.as_slice());
                        }

                        // Fast mode: exact multiset + predicate preservation.
                        let mut idx = DoubleIndexBuf::try_new(n).unwrap();
                        idx.active_mut().copy_from_slice(&base_order);
                        let (lr, rr) = part
                            .split(&mut idx, part.root_range(), col, dec, &fast_cfg, &pool4)
                            .unwrap();
                        assert_eq!(lr.len, exp_l.len());
                        assert_eq!(rr.len, exp_r.len());
                        for &rid in &idx.active()[lr.as_range()] {
                            assert!(dec.eval_bin(logical[rid as usize]));
                        }
                        for &rid in &idx.active()[rr.as_range()] {
                            assert!(!dec.eval_bin(logical[rid as usize]));
                        }
                    }
                }
            }
        }

        // Verify moderate-sparse (95%) and ultra-sparse (99.9%) outer-nonzero bulk run-copy
        // including duplicate bagged indices!
        let sp_n = if cfg!(miri) { 128 } else { 4_096 };
        for denom in [20usize, 1_000] {
            let (sp_rows, sp_bins) = make_sparse_u8(sp_n, 64, 0, denom, 0x9599 + denom as u64);
            let sp_dense: Vec<u16> = expand_sparse_u8(sp_n, &sp_rows, &sp_bins, 0)
                .into_iter()
                .map(u16::from)
                .collect();
            let col = PartitionColumn::SparseU8 {
                num_rows: sp_n,
                num_bins: 64,
                row_indices: &sp_rows,
                bins: &sp_bins,
                most_freq_bin: 0,
            };
            // Sorted with duplicate bagged indices!
            let mut bagged = Vec::with_capacity(sp_n);
            for i in 0..sp_n {
                bagged.push(((i / 2) * 2) as u32);
            }
            for default_left in [false, true] {
                let dec = SplitDecision {
                    kind: SplitKind::Numerical {
                        threshold: if default_left { 0 } else { 30 },
                    },
                    missing_bin: Some(63),
                    default_left,
                };
                let (exp_l, exp_r) = reference_split_u16(&bagged, &sp_dense, dec);
                let mut exp_all = exp_l.clone();
                exp_all.extend_from_slice(&exp_r);

                let mut part = DataPartition::try_new(sp_n, 4).unwrap();
                for pool in [&pool1, &pool4] {
                    let mut idx = DoubleIndexBuf::try_new(sp_n).unwrap();
                    idx.active_mut().copy_from_slice(&bagged);
                    let (lr, rr) = part
                        .split(&mut idx, part.root_range(), col, dec, &det_small, pool)
                        .unwrap();
                    assert_eq!(lr.len, exp_l.len());
                    assert_eq!(rr.len, exp_r.len());
                    assert_eq!(idx.active(), exp_all.as_slice());
                }
            }
        }

        // Verify corrupt bins & zero BundledSparse bins are rejected cleanly in both serial & parallel!
        let err_n = 72usize;
        let dec_err = SplitDecision {
            kind: SplitKind::Numerical { threshold: 2 },
            missing_bin: None,
            default_left: false,
        };
        let mut bad_u4 = vec![0u8; err_n / 2];
        bad_u4[19] = 0x90; // bin 9 >= 8
        let mut bad_u16 = vec![0u16; err_n];
        bad_u16[41] = 300; // >= 300
        let bad_bdu8 = vec![40u8; err_n]; // >= 40
        let bad_bsu8_rows = vec![5u32, 20];
        let bad_bsu8_bins = vec![0u8, 12]; // 0 is omitted!
        for &backend in &backends {
            let mut part = DataPartition::try_new(err_n, 4)
                .unwrap()
                .with_backend(backend);
            for col in [
                PartitionColumn::DenseU4 {
                    num_rows: err_n,
                    packed_bins: &bad_u4,
                    num_bins: 8,
                },
                PartitionColumn::DenseU16 {
                    bins: &bad_u16,
                    num_bins: 300,
                },
                PartitionColumn::BundledDenseU8 {
                    bins: &bad_bdu8,
                    window: win_u8,
                },
                PartitionColumn::BundledSparseU8 {
                    num_rows: err_n,
                    row_indices: &bad_bsu8_rows,
                    bins: &bad_bsu8_bins,
                    window: win_u8,
                },
            ] {
                for pool in [&pool1, &pool4] {
                    let mut idx = DoubleIndexBuf::try_new(err_n).unwrap();
                    assert!(matches!(
                        part.split(&mut idx, part.root_range(), col, dec_err, &det_small, pool),
                        Err(ArborError::InvalidData { .. })
                    ));
                }
            }
        }
    }

    #[test]
    fn data_partition_estimated_bytes_monotonic_and_validated() {
        assert!(DataPartition::estimated_bytes(0, 1).is_err());
        assert!(DataPartition::estimated_bytes(1024, 0).is_err());
        assert!(DataPartition::estimated_bytes(1024, MAX_POOL_THREADS + 1).is_err());

        let e_small = DataPartition::estimated_bytes(1_000, 1).unwrap();
        let e_more_threads = DataPartition::estimated_bytes(1_000, 4).unwrap();
        let e_more_rows = DataPartition::estimated_bytes(100_000, 4).unwrap();
        assert!(e_small > 0);
        assert!(e_more_threads > e_small);
        assert!(e_more_rows > e_more_threads);

        // Exact formula check for N = 5120 (B_512 = 10, C_fast = ceil(10/8) = 2, T = 2).
        let exact = DataPartition::estimated_bytes(5120, 2).unwrap();
        let expected = 64 * 10
            + 2 * 10
            + 2 * core::mem::size_of::<CachePadded<ThreadPartitionState>>().max(128)
            + 4 * 2 * 2;
        assert_eq!(exact, expected);
    }

    #[test]
    fn fast_serial_threshold_boundary_parallel_deterministic_matches_serial() {
        let sizes: &[usize] = if cfg!(miri) {
            &[FAST_SERIAL_THRESHOLD, FAST_SERIAL_THRESHOLD + 1, 128]
        } else {
            &[FAST_SERIAL_THRESHOLD, FAST_SERIAL_THRESHOLD + 1, 30_000]
        };
        let det = DeterminismConfig {
            seed: 7,
            deterministic: true,
            deterministic_row_block_size: 2048,
        };
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let dec = SplitDecision {
            kind: SplitKind::Numerical { threshold: 127 },
            missing_bin: Some(255),
            default_left: true,
        };
        let backends: Vec<PartitionBackend> = if is_avx2_available() {
            vec![PartitionBackend::Scalar, PartitionBackend::Avx2]
        } else {
            vec![PartitionBackend::Scalar]
        };

        for &n in sizes {
            let bins = make_dense_bins(n, 256, 0xD47A_0000 + n as u64);
            let col = PartitionColumn::DenseU8 {
                bins: &bins,
                num_bins: 256,
            };
            for &backend in &backends {
                let mut part = DataPartition::try_new(n, 4).unwrap().with_backend(backend);
                let mut idx1 = DoubleIndexBuf::try_new(n).unwrap();
                let mut idx4 = DoubleIndexBuf::try_new(n).unwrap();
                let (l1, r1) = part
                    .split(&mut idx1, part.root_range(), col, dec, &det, &pool1)
                    .unwrap();
                let (l4, r4) = part
                    .split(&mut idx4, part.root_range(), col, dec, &det, &pool4)
                    .unwrap();
                assert_eq!((l1, r1), (l4, r4));
                assert_eq!(idx1.active(), idx4.active());
            }
        }
    }

    #[test]
    fn split_with_side_ping_pong_depth_0_to_10_matches_naive_retain_oracle() {
        // Exercises `DataPartition::split_with_side` alternating `side 0 <-> side 1` across
        // depth 0..10 (including degenerate all-left and all-right splits, invalid `src_side`,
        // serial + parallel, det + fast, Scalar + Avx2) against an independent `Vec::retain`
        // oracle with zero shared helpers.
        let n: usize = if cfg!(miri) { 160 } else { 24_576 };
        let det = DeterminismConfig {
            seed: 42,
            deterministic: true,
            deterministic_row_block_size: if cfg!(miri) { 32 } else { 2048 },
        };
        let fast = DeterminismConfig {
            seed: 42,
            deterministic: false,
            deterministic_row_block_size: det.deterministic_row_block_size,
        };
        let pool4 = ThreadPool::new(4).unwrap();
        let bins = make_dense_bins(n, 256, 0x91A9_9046_0001);
        let col = PartitionColumn::DenseU8 {
            bins: &bins,
            num_bins: 256,
        };
        let backends: Vec<PartitionBackend> = if is_avx2_available() {
            vec![PartitionBackend::Scalar, PartitionBackend::Avx2]
        } else {
            vec![PartitionBackend::Scalar]
        };

        // Reject invalid `src_side > 1`.
        {
            let mut part = DataPartition::try_new(n, 4).unwrap();
            let mut idx = DoubleIndexBuf::try_new(n).unwrap();
            let dec = SplitDecision {
                kind: SplitKind::Numerical { threshold: 127 },
                missing_bin: None,
                default_left: true,
            };
            assert!(matches!(
                part.split_with_side(&mut idx, part.root_range(), 2, col, dec, &det, &pool4),
                Err(ArborError::InvalidConfig {
                    field: "src_side",
                    ..
                })
            ));
        }

        // Split thresholds covering normal, degenerate all-left (255), and degenerate all-right
        // (categorical empty bitset) across 10 depths.
        let empty_cat = [0u64; 4];
        let mut thresholds: Vec<(bool, u16)> = Vec::new();
        for depth in 0..10u16 {
            match depth {
                2 => thresholds.push((false, 255)), // degenerate all-left
                5 => thresholds.push((true, 0)),    // degenerate all-right (empty cat bitset)
                _ => thresholds.push((false, 128u16.wrapping_sub(depth * 9))),
            }
        }

        for &backend in &backends {
            for (is_det, cfg) in [(true, &det), (false, &fast)] {
                let mut part = DataPartition::try_new(n, 4).unwrap().with_backend(backend);
                let mut idx = DoubleIndexBuf::try_new(n).unwrap();

                // Active leaves tracked as `(NodeRange, buf_side, oracle_vec)`.
                let mut leaves: Vec<(NodeRange, u8, Vec<u32>)> =
                    vec![(part.root_range(), 0, (0..n as u32).collect())];
                let mut saw_side_1 = false;

                for (depth, &(is_empty_cat, th)) in thresholds.iter().enumerate() {
                    let dec = if is_empty_cat {
                        SplitDecision {
                            kind: SplitKind::CategoricalBitset {
                                left_bitset: &empty_cat,
                            },
                            missing_bin: None,
                            default_left: false,
                        }
                    } else {
                        SplitDecision {
                            kind: SplitKind::Numerical { threshold: th },
                            missing_bin: None,
                            default_left: true,
                        }
                    };

                    // Split the largest current leaf to exercise both parallel (> threshold)
                    // and serial (<= threshold) ping-pong transitions across depth 0..10.
                    let target_pos = leaves
                        .iter()
                        .enumerate()
                        .max_by_key(|(_, (r, _, _))| r.len)
                        .map(|(i, _)| i)
                        .unwrap();
                    let (range, src_side, oracle_ids) = leaves.remove(target_pos);
                    let (l_r, r_r, dst_side) = part
                        .split_with_side(&mut idx, range, src_side, col, dec, cfg, &pool4)
                        .unwrap();
                    if dst_side == 1 {
                        saw_side_1 = true;
                    }

                    // Independent `Vec::retain` oracle.
                    let mut exp_left = oracle_ids.clone();
                    exp_left.retain(|&rid| {
                        let b = u16::from(bins[rid as usize]);
                        if is_empty_cat { false } else { b <= th }
                    });
                    let mut exp_right = oracle_ids;
                    exp_right.retain(|&rid| {
                        let b = u16::from(bins[rid as usize]);
                        if is_empty_cat { true } else { b > th }
                    });

                    assert_eq!(l_r.len, exp_left.len(), "depth {depth} left len");
                    assert_eq!(r_r.len, exp_right.len(), "depth {depth} right len");
                    if is_empty_cat || th == 255 {
                        assert_eq!(
                            dst_side, src_side,
                            "degenerate split at depth {depth} must stay on src_side with 0 writes"
                        );
                    }

                    let dst_buf = if dst_side == 0 {
                        idx.active()
                    } else {
                        idx.scratch()
                    };
                    let got_left = &dst_buf[l_r.as_range()];
                    let got_right = &dst_buf[r_r.as_range()];
                    if is_det {
                        assert_eq!(
                            got_left,
                            exp_left.as_slice(),
                            "det depth {depth} {backend:?} left exact order"
                        );
                        assert_eq!(
                            got_right,
                            exp_right.as_slice(),
                            "det depth {depth} {backend:?} right exact order"
                        );
                    } else {
                        let mut gl = got_left.to_vec();
                        let mut gr = got_right.to_vec();
                        let mut el = exp_left.clone();
                        let mut er = exp_right.clone();
                        gl.sort_unstable();
                        gr.sort_unstable();
                        el.sort_unstable();
                        er.sort_unstable();
                        assert_eq!(gl, el, "fast depth {depth} {backend:?} left multiset");
                        assert_eq!(gr, er, "fast depth {depth} {backend:?} right multiset");
                    }

                    if l_r.len > 0 {
                        leaves.push((l_r, dst_side, exp_left));
                    }
                    if r_r.len > 0 {
                        leaves.push((r_r, dst_side, exp_right));
                    }
                }
                assert!(
                    saw_side_1,
                    "expected at least one parallel ping-pong flip to side 1 (is_det={is_det}, {backend:?})"
                );

                // Verify ALL remaining leaves still hold their exact uncorrupted indices on their
                // recorded `buf_side` after 10 levels of alternating splits!
                for (r, side, exp) in &leaves {
                    let buf = if *side == 0 {
                        idx.active()
                    } else {
                        idx.scratch()
                    };
                    if is_det {
                        assert_eq!(&buf[r.as_range()], exp.as_slice());
                    } else {
                        let mut got = buf[r.as_range()].to_vec();
                        let mut want = exp.clone();
                        got.sort_unstable();
                        want.sort_unstable();
                        assert_eq!(got, want);
                    }
                }
            }
        }
    }
}
