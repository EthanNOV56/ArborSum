//! Two-pass streaming row-block builder and quantizer.
//!
//! Provides compile-time phase-safe 2-pass streaming dataset construction without ever
//! materializing a full dense `f64` matrix in RAM:
//!
//! 1. **Pass 1 ([`StreamingRowBlockBuilder`])**: Ingests arbitrary sequences of zero-copy
//!    [`RowBlockView`] chunks (row-major, column-major, or CSR; `f32` or `f64`) into
//!    [`ReservoirSampler`], tracking exact full-stream row counts, missing counts, zero counts,
//!    and categorical coverage while fitting [`BinMappers`] in parallel via [`ThreadPool`].
//! 2. **Pass 2 ([`StreamingQuantizer`])**: Validates exact row/column consistency and quantizes
//!    incoming [`RowBlockView`] chunks directly into 64-byte aligned [`ColumnChunkWriter`]s
//!    (`Trivial`, `DenseU4`, `DenseU8`, `DenseU16`, `SparseU8`, `SparseU16`) in parallel, preserving
//!    bit-for-bit identity across thread counts, chunk boundaries, and dense/CSR formats (including
//!    CSR columns where `most_freq_bin != default_bin`).
//!
//! [`StreamingQuantizer::try_from_mappers`] also supports 1-pass streaming quantization of
//! validation or test blocks against pre-fitted training [`BinMappers`].

#![deny(unsafe_code)]

use std::sync::Mutex;

use crate::binning::mapper::{BinMapper, BinMappers, validate_categorical_training_value};
use crate::binning::reservoir::ReservoirSampler;
use crate::config::{BinningConfig, DeterminismConfig};
use crate::dataset::{
    ColMajorView, ColumnChunkWriter, CsrView, FeatureColumnMeta, FloatElement, QuantizedDataset,
    RowBlockView, RowMajorView,
};
use crate::error::{ArborError, Result};
use crate::parallel::ThreadPool;
use crate::types::FeatureKind;

/// Default row sub-block size (`16,384` rows) used when streaming full views through
/// [`StreamingRowBlockBuilder`] and [`StreamingQuantizer`].
pub const DEFAULT_STREAMING_BLOCK_ROWS: usize = 16_384;

/// Row tile height matching one 64-byte `DenseU4` cache line (2 cache lines for `DenseU8`,
/// 4 cache lines for `DenseU16`) per column.
const ROW_MAJOR_TILE_ROWS: usize = 128;

/// Minimum logical cell count before dispatching parallel Pass-1/Pass-2 workers across [`ThreadPool`].
#[cfg(not(miri))]
const PARALLEL_CELL_THRESHOLD: usize = 8_192;

/// Reduced parallel threshold under Miri so multi-thread streaming paths execute quickly.
#[cfg(miri)]
const PARALLEL_CELL_THRESHOLD: usize = 64;

/// Maximum element count packed per temporary contiguous sub-chunk when Pass 1 receives a
/// strided (row-sliced) [`ColMajorView`] (`<= 4 MiB` for `f32`, `<= 8 MiB` for `f64`).
#[cfg(not(miri))]
const MAX_STRIDED_PACK_CELLS: usize = 1_048_576;

/// Reduced strided packing sub-chunk cap under Miri to exercise multi-chunk packing quickly.
#[cfg(miri)]
const MAX_STRIDED_PACK_CELLS: usize = 256;

/// Maximum row count processed per CSR Pass-2 transpose chunk to keep temporary CSC buffers bounded.
#[cfg(not(miri))]
const CSR_PASS2_CHUNK_ROWS: usize = DEFAULT_STREAMING_BLOCK_ROWS;

/// Reduced CSR Pass-2 chunk height under Miri to exercise multi-chunk CSR Pass 2 quickly.
#[cfg(miri)]
const CSR_PASS2_CHUNK_ROWS: usize = 64;

type IndexedError = (usize, usize, ArborError);
type MutChunkSlot<'a, T> = Mutex<Option<(usize, &'a mut [T])>>;

#[inline]
fn merge_earliest_error(best: &mut Option<IndexedError>, candidate: Option<IndexedError>) {
    if let Some(cand) = candidate {
        let replace = match best {
            None => true,
            Some((br, bc, _)) => (cand.0, cand.1) < (*br, *bc),
        };
        if replace {
            *best = Some(cand);
        }
    }
}

/// Safe parallel mutable-slice chunk executor backed by [`ThreadPool::broadcast`].
fn parallel_for_each_mut_chunk<T: Send, F>(pool: &ThreadPool, slice: &mut [T], f: F)
where
    F: Fn(usize, &mut [T]) + Sync,
{
    if slice.is_empty() {
        return;
    }
    let n_threads = pool.num_threads().min(slice.len());
    if n_threads <= 1 {
        f(0, slice);
        return;
    }
    let base_size = slice.len() / n_threads;
    let remainder = slice.len() % n_threads;
    let mut chunks: Vec<MutChunkSlot<'_, T>> = Vec::with_capacity(n_threads);
    let mut rest = slice;
    let mut offset = 0usize;
    for tid in 0..n_threads {
        let len = base_size + usize::from(tid < remainder);
        let (head, tail) = rest.split_at_mut(len);
        chunks.push(Mutex::new(Some((offset, head))));
        offset += len;
        rest = tail;
    }
    pool.broadcast(|tid, _| {
        if let Some(slot) = chunks.get(tid) {
            let taken = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some((start, chunk)) = taken {
                f(start, chunk);
            }
        }
    });
}

/// Private helper trait dispatching contiguous packed column-major buffers into [`ReservoirSampler`].
trait StreamFloat: FloatElement {
    fn push_contiguous_col_major(
        sampler: &mut ReservoirSampler,
        data: &[Self],
        n_rows: usize,
        n_cols: usize,
        pool: &ThreadPool,
    ) -> Result<()>;
}

impl StreamFloat for f32 {
    #[inline]
    fn push_contiguous_col_major(
        sampler: &mut ReservoirSampler,
        data: &[Self],
        n_rows: usize,
        n_cols: usize,
        pool: &ThreadPool,
    ) -> Result<()> {
        sampler.push_col_major_f32(data, n_rows, n_cols, pool)
    }
}

impl StreamFloat for f64 {
    #[inline]
    fn push_contiguous_col_major(
        sampler: &mut ReservoirSampler,
        data: &[Self],
        n_rows: usize,
        n_cols: usize,
        pool: &ThreadPool,
    ) -> Result<()> {
        sampler.push_col_major_f64(data, n_rows, n_cols, pool)
    }
}

#[inline]
fn validate_pass1_cell(
    val: f64,
    kind: FeatureKind,
    context: &'static str,
    global_row: usize,
) -> Result<()> {
    match kind {
        FeatureKind::Numerical => {
            if val.is_infinite() {
                return Err(ArborError::InvalidFloat {
                    context,
                    index: global_row,
                    value: val,
                });
            }
            Ok(())
        }
        FeatureKind::Categorical { cardinality } => {
            let _ = validate_categorical_training_value(val, cardinality, context, global_row)?;
            Ok(())
        }
    }
}

fn push_strided_col_major_pass1<T: StreamFloat>(
    sampler: &mut ReservoirSampler,
    view: ColMajorView<'_, T>,
    pool: &ThreadPool,
) -> Result<()> {
    const CTX: &str = "StreamingRowBlockBuilder::push_pass1";
    let n_rows = view.n_rows();
    let n_cols = view.n_cols();
    let prev_total = sampler.total_rows();
    let feature_kinds = sampler.feature_kinds();

    // Read-only upfront validation ensures strong error atomicity before mutating `sampler`.
    let run_parallel = pool.num_threads() > 1
        && n_cols > 1
        && n_rows.saturating_mul(n_cols) >= PARALLEL_CELL_THRESHOLD;

    if !run_parallel {
        let mut earliest: Option<IndexedError> = None;
        for (c, &kind) in feature_kinds.iter().enumerate() {
            let col_slice = view.col(c)?;
            let row_limit = earliest.as_ref().map_or(n_rows, |&(br, _, _)| br + 1);
            for (r, &raw) in col_slice.iter().enumerate().take(row_limit) {
                if let Err(err) = validate_pass1_cell(raw.to_f64(), kind, CTX, prev_total + r) {
                    merge_earliest_error(&mut earliest, Some((r, c, err)));
                    break;
                }
            }
        }
        if let Some((_, _, err)) = earliest {
            return Err(err);
        }
    } else {
        let mut col_errs: Vec<Option<IndexedError>> = (0..n_cols).map(|_| None).collect();
        parallel_for_each_mut_chunk(pool, &mut col_errs, |start_c, chunk| {
            for (off, err_slot) in chunk.iter_mut().enumerate() {
                let c = start_c + off;
                let kind = feature_kinds[c];
                if let Ok(col_slice) = view.col(c) {
                    for (r, &raw) in col_slice.iter().enumerate() {
                        if let Err(err) =
                            validate_pass1_cell(raw.to_f64(), kind, CTX, prev_total + r)
                        {
                            *err_slot = Some((r, c, err));
                            break;
                        }
                    }
                }
            }
        });
        let mut earliest: Option<IndexedError> = None;
        for err_slot in &mut col_errs {
            merge_earliest_error(&mut earliest, err_slot.take());
        }
        if let Some((_, _, err)) = earliest {
            return Err(err);
        }
    }

    // Stream into the reservoir in bounded-memory contiguous column-major sub-chunks.
    // Exact chunk-size invariance of `ReservoirSampler` preserves bit-identical outputs.
    let chunk_rows = (MAX_STRIDED_PACK_CELLS / n_cols).max(1).min(n_rows);
    let mut packed: Vec<T> = Vec::with_capacity(chunk_rows * n_cols);
    let mut start = 0usize;
    while start < n_rows {
        let len = (n_rows - start).min(chunk_rows);
        packed.clear();
        for c in 0..n_cols {
            let col_slice = view.col_slice(c, start..start + len)?;
            packed.extend_from_slice(col_slice);
        }
        T::push_contiguous_col_major(sampler, &packed, len, n_cols, pool)?;
        start += len;
    }

    Ok(())
}

#[inline]
fn column_meta_from_mapper(mapper: &BinMapper) -> FeatureColumnMeta {
    FeatureColumnMeta {
        kind: mapper.feature_kind(),
        num_bins: mapper.num_bins(),
        default_bin: mapper.default_bin(),
        most_freq_bin: mapper.most_freq_bin(),
        missing_bin: mapper.missing_bin(),
        has_missing: mapper.has_missing(),
        is_trivial: mapper.is_trivial(),
        sparse_rate: mapper.sparse_rate(),
    }
}

/// Two-pass streaming builder that fits [`BinMappers`] via reservoir sampling in Pass 1
/// and transitions into [`StreamingQuantizer`] for Pass-2 direct quantization into 64-byte
/// aligned [`crate::dataset::FeatureColumn`]s without materializing a dense `f64` matrix.
#[derive(Debug)]
pub struct StreamingRowBlockBuilder {
    sampler: ReservoirSampler,
    binning: BinningConfig,
    determinism: DeterminismConfig,
}

impl StreamingRowBlockBuilder {
    /// Initializes a Pass-1 streaming builder after validating `feature_kinds`, `binning`, and
    /// `determinism`.
    pub fn try_new(
        feature_kinds: Vec<FeatureKind>,
        binning: BinningConfig,
        determinism: DeterminismConfig,
    ) -> Result<Self> {
        binning.validate()?;
        determinism.validate()?;
        let sampler = ReservoirSampler::try_new(feature_kinds, binning, determinism.seed)?;
        Ok(Self {
            sampler,
            binning,
            determinism,
        })
    }

    /// Number of features configured for this stream (`>= 1`).
    #[inline]
    pub fn n_features(&self) -> usize {
        self.sampler.n_features()
    }

    /// Total number of rows ingested across all Pass-1 blocks so far.
    #[inline]
    pub fn total_rows(&self) -> usize {
        self.sampler.total_rows()
    }

    /// Number of rows currently retained in the Pass-1 reservoir.
    #[inline]
    pub fn sampled_rows(&self) -> usize {
        self.sampler.sampled_rows()
    }

    /// Logical feature kinds for all columns.
    #[inline]
    pub fn feature_kinds(&self) -> &[FeatureKind] {
        self.sampler.feature_kinds()
    }

    /// Validated binning configuration used when fitting [`BinMappers`].
    #[inline]
    pub fn binning(&self) -> &BinningConfig {
        &self.binning
    }

    /// Validated determinism configuration governing reservoir seeding.
    #[inline]
    pub fn determinism(&self) -> &DeterminismConfig {
        &self.determinism
    }

    /// Exact full-stream missing counts per feature across all Pass-1 rows ingested so far.
    #[inline]
    pub fn global_missing_counts(&self) -> &[usize] {
        self.sampler.global_missing_counts()
    }

    /// Exact full-stream canonical `0.0` counts per feature across all Pass-1 rows ingested so far.
    #[inline]
    pub fn global_zero_counts(&self) -> &[usize] {
        self.sampler.global_zero_counts()
    }

    /// Validates and ingests one [`RowBlockView`] into Pass 1.
    ///
    /// Rejects column-count mismatches (`ShapeMismatch`), total row overflow beyond `u32::MAX`
    /// (`InvalidData`), `±inf` (`InvalidFloat`), and invalid categorical inputs (`InvalidData`)
    /// atomically without mutating builder state on error.
    pub fn push_pass1(&mut self, block: RowBlockView<'_>, pool: &ThreadPool) -> Result<()> {
        const CTX: &str = "StreamingRowBlockBuilder::push_pass1";
        if block.n_cols() != self.n_features() {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.n_features(),
                actual: block.n_cols(),
            });
        }
        let next_total = self
            .total_rows()
            .checked_add(block.n_rows())
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: "total row count overflow".to_string(),
            })?;
        if next_total > u32::MAX as usize {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "total row count {next_total} exceeds u32::MAX ({})",
                    u32::MAX
                ),
            });
        }

        match block {
            RowBlockView::RowMajorF32(v) => {
                self.sampler
                    .push_row_major_f32(v.data(), v.n_rows(), v.n_cols(), pool)
            }
            RowBlockView::RowMajorF64(v) => {
                self.sampler
                    .push_row_major_f64(v.data(), v.n_rows(), v.n_cols(), pool)
            }
            RowBlockView::ColMajorF32(v) => {
                if let Some(data) = v.contiguous_data() {
                    self.sampler
                        .push_col_major_f32(data, v.n_rows(), v.n_cols(), pool)
                } else {
                    push_strided_col_major_pass1(&mut self.sampler, v, pool)
                }
            }
            RowBlockView::ColMajorF64(v) => {
                if let Some(data) = v.contiguous_data() {
                    self.sampler
                        .push_col_major_f64(data, v.n_rows(), v.n_cols(), pool)
                } else {
                    push_strided_col_major_pass1(&mut self.sampler, v, pool)
                }
            }
            RowBlockView::CsrF32(v) => self.sampler.push_csr_f32(
                v.n_rows(),
                v.n_cols(),
                v.indptr(),
                v.indices(),
                v.values(),
                pool,
            ),
            RowBlockView::CsrF64(v) => self.sampler.push_csr_f64(
                v.n_rows(),
                v.n_cols(),
                v.indptr(),
                v.indices(),
                v.values(),
                pool,
            ),
        }
    }

    /// Completes Pass 1, fits all per-feature [`BinMapper`]s in parallel across `pool`,
    /// pre-allocates [`ColumnChunkWriter`]s for the exact observed `total_rows`, and transitions
    /// into [`StreamingQuantizer`] for Pass 2.
    ///
    /// Rejects calling `finish_pass1` after `0` ingested rows with [`ArborError::InvalidData`].
    pub fn finish_pass1(self, pool: &ThreadPool) -> Result<StreamingQuantizer> {
        let total_rows = self.sampler.total_rows();
        if total_rows == 0 {
            return Err(ArborError::InvalidData {
                context: "StreamingRowBlockBuilder::finish_pass1",
                reason: "cannot finish Pass 1 after 0 ingested rows".to_string(),
            });
        }
        let mappers = self.sampler.finish(pool)?;
        StreamingQuantizer::try_from_mappers(mappers, total_rows, self.binning.sparse_threshold)
    }
}

#[derive(Clone, Copy, Debug)]
enum ColumnWriteMode {
    Trivial,
    DenseU4,
    DenseU8,
    DenseU16,
    Sparse { most_freq_bin: u16 },
}

#[derive(Clone, Copy, Debug)]
enum CsrColPolicy {
    Trivial,
    DenseU4 {
        default_bin: u8,
    },
    DenseU8 {
        default_bin: u8,
    },
    DenseU16 {
        default_bin: u16,
    },
    SparseSameDefault {
        most_freq_bin: u16,
    },
    SparseDiffDefault {
        default_bin: u16,
        most_freq_bin: u16,
    },
}

#[inline]
fn should_keep_csr_entry(policy: CsrColPolicy, bin: u16) -> bool {
    match policy {
        CsrColPolicy::Trivial => false,
        CsrColPolicy::DenseU4 { default_bin } | CsrColPolicy::DenseU8 { default_bin } => {
            bin != u16::from(default_bin)
        }
        CsrColPolicy::DenseU16 { default_bin } => bin != default_bin,
        CsrColPolicy::SparseSameDefault { most_freq_bin } => bin != most_freq_bin,
        CsrColPolicy::SparseDiffDefault { .. } => true,
    }
}

enum DenseSliceMut<'a> {
    None,
    U4(&'a mut [u8]),
    U8(&'a mut [u8]),
    U16(&'a mut [u16]),
}

fn borrow_dense_slices_mut<'a>(
    writers: &'a mut [ColumnChunkWriter],
    col_modes: &[ColumnWriteMode],
    body_global_start: usize,
    body_rows: usize,
) -> Result<Vec<DenseSliceMut<'a>>> {
    const CTX: &str = "StreamingRowBlockBuilder::push_pass2_row_major";
    let mut dense_slices = Vec::with_capacity(writers.len());
    for (c, writer) in writers.iter_mut().enumerate() {
        dense_slices.push(match col_modes[c] {
            ColumnWriteMode::DenseU4 => {
                let slice = writer
                    .dense_u4_packed_slice_mut(body_global_start, body_rows)?
                    .ok_or_else(|| ArborError::InvalidData {
                        context: CTX,
                        reason: format!("column {c}: expected DenseU4 writer storage"),
                    })?;
                DenseSliceMut::U4(slice)
            }
            ColumnWriteMode::DenseU8 => {
                let slice = writer
                    .dense_u8_slice_mut(body_global_start, body_rows)?
                    .ok_or_else(|| ArborError::InvalidData {
                        context: CTX,
                        reason: format!("column {c}: expected DenseU8 writer storage"),
                    })?;
                DenseSliceMut::U8(slice)
            }
            ColumnWriteMode::DenseU16 => {
                let slice = writer
                    .dense_u16_slice_mut(body_global_start, body_rows)?
                    .ok_or_else(|| ArborError::InvalidData {
                        context: CTX,
                        reason: format!("column {c}: expected DenseU16 writer storage"),
                    })?;
                DenseSliceMut::U16(slice)
            }
            ColumnWriteMode::Trivial | ColumnWriteMode::Sparse { .. } => DenseSliceMut::None,
        });
    }
    Ok(dense_slices)
}

struct RowMajorStripTask<'a> {
    strip_start: usize,
    strip_len: usize,
    dense_slices: Vec<DenseSliceMut<'a>>,
}

struct RowMajorStripResult {
    sparse: Vec<Vec<(u32, u16)>>,
    first_err: Option<IndexedError>,
}

struct ColPass2Output {
    staged_sparse: Vec<(u32, u16)>,
    first_err: Option<IndexedError>,
}

struct RowMajorQuantCtx<'a, T: FloatElement> {
    data: &'a [T],
    n_cols: usize,
    row_offset: usize,
    mappers: &'a [BinMapper],
    col_modes: &'a [ColumnWriteMode],
    sparse_slot_of_col: &'a [Option<usize>],
}

struct ColMajorQuantCtx<'a> {
    col: usize,
    row_limit: usize,
    row_offset: usize,
    mapper: &'a BinMapper,
}

struct CsrPartCsc {
    col_offsets: Vec<usize>,
    entries: Vec<(u32, u16)>,
    explicit_counts: Vec<usize>,
    first_err: Option<IndexedError>,
}

/// Pass-2 streaming quantizer initialized from fitted [`BinMappers`] and an exact `total_rows`.
///
/// Accepts arbitrary [`RowBlockView`] chunks whose row counts sum to `total_rows` and writes
/// quantized bins directly into pre-allocated 64-byte aligned [`ColumnChunkWriter`]s without
/// materializing a full dense `f64` matrix.
#[derive(Debug)]
pub struct StreamingQuantizer {
    mappers: BinMappers,
    column_meta: Vec<FeatureColumnMeta>,
    writers: Vec<ColumnChunkWriter>,
    total_rows: usize,
    written_rows: usize,
}

impl StreamingQuantizer {
    /// Initializes a Pass-2 streaming quantizer directly from pre-fitted [`BinMappers`], exact
    /// target `total_rows` (`1..=u32::MAX`), and `sparse_threshold` (`(0.0, 1.0]`).
    ///
    /// Enables 1-pass streaming quantization of validation or test datasets against fitted
    /// training mappers.
    pub fn try_from_mappers(
        mappers: BinMappers,
        total_rows: usize,
        sparse_threshold: f64,
    ) -> Result<Self> {
        const CTX: &str = "StreamingQuantizer::try_from_mappers";
        if total_rows == 0 || u32::try_from(total_rows).is_err() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("total_rows must be in 1..={}, got {total_rows}", u32::MAX),
            });
        }
        if !sparse_threshold.is_finite() || sparse_threshold <= 0.0 || sparse_threshold > 1.0 {
            return Err(ArborError::InvalidConfig {
                field: "sparse_threshold",
                reason: format!("must be finite and in (0.0, 1.0], got {sparse_threshold}"),
            });
        }

        let n_features = mappers.len();
        let mut column_meta = Vec::with_capacity(n_features);
        let mut writers = Vec::with_capacity(n_features);
        for mapper in mappers.as_slice() {
            let meta = column_meta_from_mapper(mapper);
            let writer = ColumnChunkWriter::try_new_for_meta(total_rows, &meta, sparse_threshold)?;
            column_meta.push(meta);
            writers.push(writer);
        }

        Ok(Self {
            mappers,
            column_meta,
            writers,
            total_rows,
            written_rows: 0,
        })
    }

    /// Fitted per-feature bin mappers governing Pass-2 quantization.
    #[inline]
    pub fn mappers(&self) -> &BinMappers {
        &self.mappers
    }

    /// Number of logical features (`>= 1`).
    #[inline]
    pub fn n_features(&self) -> usize {
        self.mappers.len()
    }

    /// Exact total number of rows expected across all Pass-2 blocks.
    #[inline]
    pub fn total_rows(&self) -> usize {
        self.total_rows
    }

    /// Number of rows quantized so far across Pass-2 blocks.
    #[inline]
    pub fn written_rows(&self) -> usize {
        self.written_rows
    }

    /// Number of rows still expected before [`Self::finish`] can succeed.
    #[inline]
    pub fn remaining_rows(&self) -> usize {
        self.total_rows - self.written_rows
    }

    /// Per-feature storage metadata derived from [`Self::mappers`].
    #[inline]
    pub fn column_metas(&self) -> &[FeatureColumnMeta] {
        &self.column_meta
    }

    /// Validates and quantizes one [`RowBlockView`] block into the underlying 64-byte aligned
    /// column writers in parallel across `pool`.
    ///
    /// Rejects column-count mismatches (`ShapeMismatch`), exceeding `total_rows` (`ShapeMismatch`),
    /// `±inf` (`InvalidFloat`), invalid categoricals (`InvalidData`), or unexpected missing values
    /// on features fitted without `missing_bin` (`InvalidData`) without advancing `written_rows`
    /// or corrupting sparse column writers.
    pub fn push_pass2(&mut self, block: RowBlockView<'_>, pool: &ThreadPool) -> Result<()> {
        const CTX: &str = "StreamingQuantizer::push_pass2";
        let n_cols = self.mappers.len();
        if block.n_cols() != n_cols {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: n_cols,
                actual: block.n_cols(),
            });
        }
        let next_written = self
            .written_rows
            .checked_add(block.n_rows())
            .ok_or_else(|| ArborError::InvalidData {
                context: CTX,
                reason: "written_rows overflow".to_string(),
            })?;
        if next_written > self.total_rows {
            return Err(ArborError::ShapeMismatch {
                context: CTX,
                expected: self.total_rows,
                actual: next_written,
            });
        }

        match block {
            RowBlockView::RowMajorF32(v) => self.push_pass2_row_major(v, pool),
            RowBlockView::RowMajorF64(v) => self.push_pass2_row_major(v, pool),
            RowBlockView::ColMajorF32(v) => self.push_pass2_col_major(v, pool),
            RowBlockView::ColMajorF64(v) => self.push_pass2_col_major(v, pool),
            RowBlockView::CsrF32(v) => self.push_pass2_csr(v, pool),
            RowBlockView::CsrF64(v) => self.push_pass2_csr(v, pool),
        }
    }

    /// Finalizes all quantized column writers into a validated [`QuantizedDataset`] and returns
    /// it together with its fitted [`BinMappers`].
    ///
    /// Rejects incomplete Pass-2 streams (`written_rows != total_rows`) with
    /// [`ArborError::ShapeMismatch`].
    pub fn finish(self) -> Result<(QuantizedDataset, BinMappers)> {
        if self.written_rows != self.total_rows {
            return Err(ArborError::ShapeMismatch {
                context: "StreamingQuantizer::finish",
                expected: self.total_rows,
                actual: self.written_rows,
            });
        }
        let mut columns = Vec::with_capacity(self.writers.len());
        for writer in self.writers {
            columns.push(writer.finish()?);
        }
        let dataset = QuantizedDataset::try_new(self.total_rows, columns, self.column_meta)?;
        Ok((dataset, self.mappers))
    }

    fn build_column_modes(&self) -> (Vec<ColumnWriteMode>, Vec<Option<usize>>, usize) {
        let n_cols = self.writers.len();
        let mut col_modes = Vec::with_capacity(n_cols);
        let mut sparse_slot_of_col = Vec::with_capacity(n_cols);
        let mut n_sparse = 0usize;
        for writer in &self.writers {
            if writer.is_trivial() {
                col_modes.push(ColumnWriteMode::Trivial);
                sparse_slot_of_col.push(None);
            } else if writer.is_dense_u4() {
                col_modes.push(ColumnWriteMode::DenseU4);
                sparse_slot_of_col.push(None);
            } else if writer.is_dense_u8() {
                col_modes.push(ColumnWriteMode::DenseU8);
                sparse_slot_of_col.push(None);
            } else if writer.is_dense_u16() {
                col_modes.push(ColumnWriteMode::DenseU16);
                sparse_slot_of_col.push(None);
            } else {
                col_modes.push(ColumnWriteMode::Sparse {
                    most_freq_bin: writer.meta().most_freq_bin,
                });
                sparse_slot_of_col.push(Some(n_sparse));
                n_sparse += 1;
            }
        }
        (col_modes, sparse_slot_of_col, n_sparse)
    }

    fn push_pass2_row_major<T: FloatElement>(
        &mut self,
        view: RowMajorView<'_, T>,
        pool: &ThreadPool,
    ) -> Result<()> {
        let block_rows = view.n_rows();
        if block_rows == 0 {
            return Ok(());
        }
        let n_cols = view.n_cols();
        let data = view.data();
        let row_offset = self.written_rows;
        let (col_modes, sparse_slot_of_col, n_sparse) = self.build_column_modes();

        // When `row_offset` is odd, peel local row 0 sequentially so the remaining rows start on
        // a strictly even global row boundary (enabling race-free disjoint `DenseU4` byte slices).
        let peel_rows = usize::from((row_offset & 1) == 1);
        let mut peel_sparse: Vec<Option<(u32, u16)>> = if peel_rows == 1 && n_sparse > 0 {
            vec![None; n_sparse]
        } else {
            Vec::new()
        };
        if peel_rows == 1 {
            let mappers = self.mappers.as_slice();
            let mut row0_bins = Vec::with_capacity(n_cols);
            for (c, mapper) in mappers.iter().enumerate() {
                let val = data[c].to_f64();
                let bin = mapper.value_to_bin_training(val, row_offset)?;
                row0_bins.push(bin);
            }
            for (c, writer) in self.writers.iter_mut().enumerate() {
                let bin = row0_bins[c];
                match col_modes[c] {
                    ColumnWriteMode::Trivial => {}
                    ColumnWriteMode::DenseU4 => {
                        writer.set_dense_u4_row(row_offset, bin as u8)?;
                    }
                    ColumnWriteMode::DenseU8 => {
                        if let Some(dst) = writer.dense_u8_slice_mut(row_offset, 1)? {
                            dst[0] = bin as u8;
                        }
                    }
                    ColumnWriteMode::DenseU16 => {
                        if let Some(dst) = writer.dense_u16_slice_mut(row_offset, 1)? {
                            dst[0] = bin;
                        }
                    }
                    ColumnWriteMode::Sparse { most_freq_bin } => {
                        if bin != most_freq_bin
                            && let Some(slot) = sparse_slot_of_col[c]
                        {
                            peel_sparse[slot] = Some((row_offset as u32, bin));
                        }
                    }
                }
            }
            if block_rows == 1 {
                if n_sparse > 0 {
                    for (c, writer) in self.writers.iter_mut().enumerate() {
                        if let Some(slot) = sparse_slot_of_col[c]
                            && let Some((row, bin)) = peel_sparse[slot]
                        {
                            writer.push_non_default(row, bin)?;
                        }
                    }
                }
                self.written_rows += 1;
                return Ok(());
            }
        }

        let body_start = peel_rows;
        let body_rows = block_rows - body_start;
        let body_global_start = row_offset + body_start;
        debug_assert_eq!(body_global_start & 1, 0);

        let total_cells = body_rows.saturating_mul(n_cols);
        let total_tiles = body_rows.div_ceil(ROW_MAJOR_TILE_ROWS);
        let n_parts = if pool.num_threads() > 1 && total_cells >= PARALLEL_CELL_THRESHOLD {
            pool.num_threads().min(total_tiles)
        } else {
            1
        };

        let quant_ctx = RowMajorQuantCtx {
            data,
            n_cols,
            row_offset,
            mappers: self.mappers.as_slice(),
            col_modes: &col_modes,
            sparse_slot_of_col: &sparse_slot_of_col,
        };

        if n_parts <= 1 {
            let mut dense_slices = borrow_dense_slices_mut(
                &mut self.writers,
                &col_modes,
                body_global_start,
                body_rows,
            )?;
            let mut staged_sparse: Vec<Vec<(u32, u16)>> =
                (0..n_sparse).map(|_| Vec::new()).collect();
            let mut first_err: Option<IndexedError> = None;

            quantize_row_major_strip(
                &quant_ctx,
                body_start,
                body_rows,
                &mut dense_slices,
                &mut staged_sparse,
                &mut first_err,
            );
            drop(dense_slices);

            if let Some((_, _, err)) = first_err {
                return Err(err);
            }
            if n_sparse > 0 {
                for (c, writer) in self.writers.iter_mut().enumerate() {
                    if let Some(slot) = sparse_slot_of_col[c] {
                        if let Some(&Some((row, bin))) = peel_sparse.get(slot) {
                            writer.push_non_default(row, bin)?;
                        }
                        if !staged_sparse[slot].is_empty() {
                            writer.extend_non_default(&staged_sparse[slot])?;
                        }
                    }
                }
            }
            self.written_rows += block_rows;
            return Ok(());
        }

        // Parallel 128-row-aligned strip quantization starting on a strictly even global row
        // (zero `DenseU4`/`DenseU8`/`DenseU16` cache-line false sharing).
        let base_tiles = total_tiles / n_parts;
        let rem_tiles = total_tiles % n_parts;

        let mut rem_dense =
            borrow_dense_slices_mut(&mut self.writers, &col_modes, body_global_start, body_rows)?;

        let mut tasks: Vec<Mutex<Option<RowMajorStripTask<'_>>>> = Vec::with_capacity(n_parts);
        let results: Vec<Mutex<Option<RowMajorStripResult>>> =
            (0..n_parts).map(|_| Mutex::new(None)).collect();

        let mut tile_cursor = 0usize;
        for p in 0..n_parts {
            let part_tiles = base_tiles + usize::from(p < rem_tiles);
            let strip_start_rel = tile_cursor * ROW_MAJOR_TILE_ROWS;
            tile_cursor += part_tiles;
            let strip_end_rel = (tile_cursor * ROW_MAJOR_TILE_ROWS).min(body_rows);
            let strip_len = strip_end_rel - strip_start_rel;
            let u4_bytes = strip_len.div_ceil(2);

            let mut part_dense: Vec<DenseSliceMut<'_>> = Vec::with_capacity(n_cols);
            for slot in &mut rem_dense {
                let cur = core::mem::replace(slot, DenseSliceMut::None);
                match cur {
                    DenseSliceMut::None => part_dense.push(DenseSliceMut::None),
                    DenseSliceMut::U4(full) => {
                        let (head, tail) = full.split_at_mut(u4_bytes);
                        *slot = DenseSliceMut::U4(tail);
                        part_dense.push(DenseSliceMut::U4(head));
                    }
                    DenseSliceMut::U8(full) => {
                        let (head, tail) = full.split_at_mut(strip_len);
                        *slot = DenseSliceMut::U8(tail);
                        part_dense.push(DenseSliceMut::U8(head));
                    }
                    DenseSliceMut::U16(full) => {
                        let (head, tail) = full.split_at_mut(strip_len);
                        *slot = DenseSliceMut::U16(tail);
                        part_dense.push(DenseSliceMut::U16(head));
                    }
                }
            }
            tasks.push(Mutex::new(Some(RowMajorStripTask {
                strip_start: body_start + strip_start_rel,
                strip_len,
                dense_slices: part_dense,
            })));
        }
        drop(rem_dense);

        pool.broadcast(|tid, _| {
            if tid < n_parts
                && let Some(mut task) = tasks[tid].lock().unwrap_or_else(|e| e.into_inner()).take()
            {
                let mut staged_sparse: Vec<Vec<(u32, u16)>> =
                    (0..n_sparse).map(|_| Vec::new()).collect();
                let mut first_err: Option<IndexedError> = None;
                quantize_row_major_strip(
                    &quant_ctx,
                    task.strip_start,
                    task.strip_len,
                    &mut task.dense_slices,
                    &mut staged_sparse,
                    &mut first_err,
                );
                *results[tid].lock().unwrap_or_else(|e| e.into_inner()) =
                    Some(RowMajorStripResult {
                        sparse: staged_sparse,
                        first_err,
                    });
            }
        });
        drop(tasks);

        let mut completed: Vec<RowMajorStripResult> = Vec::with_capacity(n_parts);
        let mut earliest: Option<IndexedError> = None;
        for slot in results {
            if let Some(mut res) = slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                merge_earliest_error(&mut earliest, res.first_err.take());
                completed.push(res);
            }
        }
        if let Some((_, _, err)) = earliest {
            return Err(err);
        }

        if n_sparse > 0 {
            let flush_err: Mutex<Option<ArborError>> = Mutex::new(None);
            parallel_for_each_mut_chunk(pool, &mut self.writers, |start_c, writer_chunk| {
                for (off, writer) in writer_chunk.iter_mut().enumerate() {
                    let c = start_c + off;
                    if let Some(slot) = sparse_slot_of_col[c] {
                        if let Some(&Some((row, bin))) = peel_sparse.get(slot)
                            && let Err(err) = writer.push_non_default(row, bin)
                        {
                            let mut guard = flush_err.lock().unwrap_or_else(|e| e.into_inner());
                            if guard.is_none() {
                                *guard = Some(err);
                            }
                            return;
                        }
                        for part in &completed {
                            let pairs = &part.sparse[slot];
                            if !pairs.is_empty()
                                && let Err(err) = writer.extend_non_default(pairs)
                            {
                                let mut guard = flush_err.lock().unwrap_or_else(|e| e.into_inner());
                                if guard.is_none() {
                                    *guard = Some(err);
                                }
                                return;
                            }
                        }
                    }
                }
            });
            if let Some(err) = flush_err.lock().unwrap_or_else(|e| e.into_inner()).take() {
                return Err(err);
            }
        }

        self.written_rows += block_rows;
        Ok(())
    }

    fn push_pass2_col_major<T: FloatElement>(
        &mut self,
        view: ColMajorView<'_, T>,
        pool: &ThreadPool,
    ) -> Result<()> {
        let block_rows = view.n_rows();
        let n_cols = view.n_cols();

        // Single-column ColMajorView is contiguous row-major; reuse strip parallelism!
        if n_cols == 1 {
            let col0 = view.col(0)?;
            let rm = RowMajorView::try_new(col0, block_rows, 1)?;
            return self.push_pass2_row_major(rm, pool);
        }

        let row_offset = self.written_rows;
        let mappers = self.mappers.as_slice();
        let run_parallel =
            pool.num_threads() > 1 && block_rows.saturating_mul(n_cols) >= PARALLEL_CELL_THRESHOLD;

        if !run_parallel {
            let mut staged: Vec<Vec<(u32, u16)>> = (0..n_cols).map(|_| Vec::new()).collect();
            let mut earliest: Option<IndexedError> = None;

            for (c, writer) in self.writers.iter_mut().enumerate() {
                let col_slice = view.col(c)?;
                let mapper = &mappers[c];
                let row_limit = earliest.as_ref().map_or(block_rows, |&(br, _, _)| br);
                let col_ctx = ColMajorQuantCtx {
                    col: c,
                    row_limit,
                    row_offset,
                    mapper,
                };
                quantize_col_major_column(
                    &col_ctx,
                    col_slice,
                    writer,
                    &mut staged[c],
                    &mut earliest,
                )?;
            }

            if let Some((_, _, err)) = earliest {
                return Err(err);
            }
            for (c, writer) in self.writers.iter_mut().enumerate() {
                if !staged[c].is_empty() {
                    writer.extend_non_default(&staged[c])?;
                }
            }
            self.written_rows += block_rows;
            return Ok(());
        }

        // Parallel column-wise quantization: DenseU8 writes directly in place; Sparse stages pairs.
        let mut work: Vec<(&mut ColumnChunkWriter, ColPass2Output)> = self
            .writers
            .iter_mut()
            .map(|w| {
                (
                    w,
                    ColPass2Output {
                        staged_sparse: Vec::new(),
                        first_err: None,
                    },
                )
            })
            .collect();

        parallel_for_each_mut_chunk(pool, &mut work, |start_c, chunk| {
            for (off, (writer, out)) in chunk.iter_mut().enumerate() {
                let c = start_c + off;
                let col_slice = match view.col(c) {
                    Ok(s) => s,
                    Err(err) => {
                        out.first_err = Some((0, c, err));
                        continue;
                    }
                };
                let col_ctx = ColMajorQuantCtx {
                    col: c,
                    row_limit: block_rows,
                    row_offset,
                    mapper: &mappers[c],
                };
                if let Err(err) = quantize_col_major_column(
                    &col_ctx,
                    col_slice,
                    writer,
                    &mut out.staged_sparse,
                    &mut out.first_err,
                ) {
                    merge_earliest_error(&mut out.first_err, Some((0, c, err)));
                }
            }
        });

        let mut earliest: Option<IndexedError> = None;
        for (_, out) in &mut work {
            merge_earliest_error(&mut earliest, out.first_err.take());
        }
        if let Some((_, _, err)) = earliest {
            return Err(err);
        }

        // Flush staged sparse entries in parallel across columns (only after all columns succeeded).
        let flush_err: Mutex<Option<ArborError>> = Mutex::new(None);
        parallel_for_each_mut_chunk(pool, &mut work, |_start_c, chunk| {
            for (writer, out) in chunk.iter_mut() {
                if !out.staged_sparse.is_empty()
                    && let Err(err) = writer.extend_non_default(&out.staged_sparse)
                {
                    let mut guard = flush_err.lock().unwrap_or_else(|e| e.into_inner());
                    if guard.is_none() {
                        *guard = Some(err);
                    }
                    return;
                }
            }
        });
        if let Some(err) = flush_err.lock().unwrap_or_else(|e| e.into_inner()).take() {
            return Err(err);
        }

        self.written_rows += block_rows;
        Ok(())
    }

    fn push_pass2_csr<T: FloatElement>(
        &mut self,
        view: CsrView<'_, T>,
        pool: &ThreadPool,
    ) -> Result<()> {
        if view.n_rows() <= CSR_PASS2_CHUNK_ROWS {
            return self.push_pass2_csr_chunk(view, pool, false);
        }

        // Validate full CSR view read-only before chunked mutation for strong error atomicity.
        validate_csr_pass2(view, self.written_rows, self.mappers.as_slice(), pool)?;

        let mut start = 0usize;
        while start < view.n_rows() {
            let end = (start + CSR_PASS2_CHUNK_ROWS).min(view.n_rows());
            let sub = view.slice_rows(start..end)?;
            self.push_pass2_csr_chunk(sub, pool, true)?;
            start = end;
        }
        Ok(())
    }

    fn build_csr_policies(&self) -> Vec<CsrColPolicy> {
        let mut policies = Vec::with_capacity(self.writers.len());
        for writer in &self.writers {
            let meta = writer.meta();
            if writer.is_trivial() {
                policies.push(CsrColPolicy::Trivial);
            } else if writer.is_dense_u4() {
                policies.push(CsrColPolicy::DenseU4 {
                    default_bin: meta.default_bin as u8,
                });
            } else if writer.is_dense_u8() {
                policies.push(CsrColPolicy::DenseU8 {
                    default_bin: meta.default_bin as u8,
                });
            } else if writer.is_dense_u16() {
                policies.push(CsrColPolicy::DenseU16 {
                    default_bin: meta.default_bin,
                });
            } else if meta.most_freq_bin == meta.default_bin {
                policies.push(CsrColPolicy::SparseSameDefault {
                    most_freq_bin: meta.most_freq_bin,
                });
            } else {
                policies.push(CsrColPolicy::SparseDiffDefault {
                    default_bin: meta.default_bin,
                    most_freq_bin: meta.most_freq_bin,
                });
            }
        }
        policies
    }

    fn push_pass2_csr_chunk<T: FloatElement>(
        &mut self,
        chunk: CsrView<'_, T>,
        pool: &ThreadPool,
        already_validated: bool,
    ) -> Result<()> {
        let chunk_rows = chunk.n_rows();
        let n_cols = chunk.n_cols();
        let row_offset = self.written_rows;
        let mappers = self.mappers.as_slice();
        let policies = self.build_csr_policies();

        // Fast path: completely zero CSR chunk (`nnz == 0`).
        if chunk.nnz() == 0 {
            if !already_validated {
                for mapper in mappers {
                    let _ = mapper.value_to_bin_training(0.0, row_offset)?;
                }
            }
            let col_parallel = pool.num_threads() > 1
                && n_cols > 1
                && chunk_rows.saturating_mul(n_cols) >= PARALLEL_CELL_THRESHOLD;
            let write_err: Mutex<Option<ArborError>> = Mutex::new(None);
            let write_zero_col = |c: usize, writer: &mut ColumnChunkWriter| -> Result<()> {
                match policies[c] {
                    CsrColPolicy::Trivial | CsrColPolicy::SparseSameDefault { .. } => Ok(()),
                    CsrColPolicy::DenseU4 { default_bin } => {
                        writer.fill_dense_u4_range(row_offset, chunk_rows, default_bin)
                    }
                    CsrColPolicy::DenseU8 { default_bin } => {
                        if let Some(dst) = writer.dense_u8_slice_mut(row_offset, chunk_rows)? {
                            dst.fill(default_bin);
                        }
                        Ok(())
                    }
                    CsrColPolicy::DenseU16 { default_bin } => {
                        if let Some(dst) = writer.dense_u16_slice_mut(row_offset, chunk_rows)? {
                            dst.fill(default_bin);
                        }
                        Ok(())
                    }
                    CsrColPolicy::SparseDiffDefault { default_bin, .. } => {
                        emit_constant_sparse_range(writer, row_offset, chunk_rows, default_bin)
                    }
                }
            };
            if col_parallel {
                parallel_for_each_mut_chunk(pool, &mut self.writers, |start_c, writer_chunk| {
                    for (off, writer) in writer_chunk.iter_mut().enumerate() {
                        if let Err(err) = write_zero_col(start_c + off, writer) {
                            let mut guard = write_err.lock().unwrap_or_else(|e| e.into_inner());
                            if guard.is_none() {
                                *guard = Some(err);
                            }
                            return;
                        }
                    }
                });
                if let Some(err) = write_err.lock().unwrap_or_else(|e| e.into_inner()).take() {
                    return Err(err);
                }
            } else {
                for (c, writer) in self.writers.iter_mut().enumerate() {
                    write_zero_col(c, writer)?;
                }
            }
            self.written_rows += chunk_rows;
            return Ok(());
        }

        // Partition rows into `n_parts` contiguous ascending slices and build compact local CSCs.
        let n_parts = if pool.num_threads() > 1 && chunk.nnz() >= PARALLEL_CELL_THRESHOLD {
            pool.num_threads().min(chunk_rows)
        } else {
            1
        };
        let base_rows = chunk_rows / n_parts;
        let rem_rows = chunk_rows % n_parts;

        let mut parts: Vec<CsrPartCsc> = (0..n_parts)
            .map(|_| CsrPartCsc {
                col_offsets: Vec::new(),
                entries: Vec::new(),
                explicit_counts: Vec::new(),
                first_err: None,
            })
            .collect();

        if n_parts == 1 {
            build_csr_part_csc(
                chunk,
                0,
                chunk_rows,
                row_offset,
                mappers,
                &policies,
                &mut parts[0],
            );
        } else {
            parallel_for_each_mut_chunk(pool, &mut parts, |part_start, part_chunk| {
                for (off, part) in part_chunk.iter_mut().enumerate() {
                    let p = part_start + off;
                    let start_r = p * base_rows + p.min(rem_rows);
                    let len_r = base_rows + usize::from(p < rem_rows);
                    build_csr_part_csc(
                        chunk,
                        start_r,
                        start_r + len_r,
                        row_offset,
                        mappers,
                        &policies,
                        part,
                    );
                }
            });
        }

        let mut earliest: Option<IndexedError> = None;
        for part in &mut parts {
            merge_earliest_error(&mut earliest, part.first_err.take());
        }

        if !already_validated {
            check_csr_omitted_zeros(chunk, row_offset, mappers, &parts, &mut earliest);
        }

        if let Some((_, _, err)) = earliest {
            return Err(err);
        }

        // Column-parallel scatter into disjoint `ColumnChunkWriter`s in ascending partition order.
        let col_parallel = pool.num_threads() > 1
            && n_cols > 1
            && (chunk.nnz() >= PARALLEL_CELL_THRESHOLD
                || chunk_rows.saturating_mul(n_cols) >= PARALLEL_CELL_THRESHOLD);

        let scatter_col = |c: usize, writer: &mut ColumnChunkWriter| -> Result<()> {
            match policies[c] {
                CsrColPolicy::Trivial => Ok(()),
                CsrColPolicy::DenseU4 { default_bin } => {
                    writer.fill_dense_u4_range(row_offset, chunk_rows, default_bin)?;
                    if let Some(dst) = writer.dense_u4_packed_bytes_mut() {
                        for part in &parts {
                            let lo = part.col_offsets[c];
                            let hi = part.col_offsets[c + 1];
                            for &(global_row, bin) in &part.entries[lo..hi] {
                                let gr = global_row as usize;
                                let byte = &mut dst[gr >> 1];
                                let nibble = (bin as u8) & 0x0F;
                                if (gr & 1) == 0 {
                                    *byte = (*byte & 0xF0) | nibble;
                                } else {
                                    *byte = (*byte & 0x0F) | (nibble << 4);
                                }
                            }
                        }
                    }
                    Ok(())
                }
                CsrColPolicy::DenseU8 { default_bin } => {
                    if let Some(dst) = writer.dense_u8_slice_mut(row_offset, chunk_rows)? {
                        dst.fill(default_bin);
                        for part in &parts {
                            let lo = part.col_offsets[c];
                            let hi = part.col_offsets[c + 1];
                            for &(global_row, bin) in &part.entries[lo..hi] {
                                dst[global_row as usize - row_offset] = bin as u8;
                            }
                        }
                    }
                    Ok(())
                }
                CsrColPolicy::DenseU16 { default_bin } => {
                    if let Some(dst) = writer.dense_u16_slice_mut(row_offset, chunk_rows)? {
                        dst.fill(default_bin);
                        for part in &parts {
                            let lo = part.col_offsets[c];
                            let hi = part.col_offsets[c + 1];
                            for &(global_row, bin) in &part.entries[lo..hi] {
                                dst[global_row as usize - row_offset] = bin;
                            }
                        }
                    }
                    Ok(())
                }
                CsrColPolicy::SparseSameDefault { .. } => {
                    for part in &parts {
                        let lo = part.col_offsets[c];
                        let hi = part.col_offsets[c + 1];
                        if lo < hi {
                            writer.extend_non_default(&part.entries[lo..hi])?;
                        }
                    }
                    Ok(())
                }
                CsrColPolicy::SparseDiffDefault {
                    default_bin,
                    most_freq_bin,
                } => scatter_csr_sparse_diff_default(
                    writer,
                    c,
                    row_offset,
                    chunk_rows,
                    default_bin,
                    most_freq_bin,
                    &parts,
                ),
            }
        };

        if col_parallel {
            let scatter_err: Mutex<Option<ArborError>> = Mutex::new(None);
            parallel_for_each_mut_chunk(pool, &mut self.writers, |start_c, writer_chunk| {
                for (off, writer) in writer_chunk.iter_mut().enumerate() {
                    if let Err(err) = scatter_col(start_c + off, writer) {
                        let mut guard = scatter_err.lock().unwrap_or_else(|e| e.into_inner());
                        if guard.is_none() {
                            *guard = Some(err);
                        }
                        return;
                    }
                }
            });
            if let Some(err) = scatter_err.lock().unwrap_or_else(|e| e.into_inner()).take() {
                return Err(err);
            }
        } else {
            for (c, writer) in self.writers.iter_mut().enumerate() {
                scatter_col(c, writer)?;
            }
        }

        self.written_rows += chunk_rows;
        Ok(())
    }
}

fn quantize_row_major_strip<T: FloatElement>(
    ctx: &RowMajorQuantCtx<'_, T>,
    strip_start: usize,
    strip_len: usize,
    dense_slices: &mut [DenseSliceMut<'_>],
    staged_sparse: &mut [Vec<(u32, u16)>],
    first_err: &mut Option<IndexedError>,
) {
    let data = ctx.data;
    let n_cols = ctx.n_cols;
    let row_offset = ctx.row_offset;
    debug_assert_eq!((row_offset + strip_start) & 1, 0);
    let mut local_tile = 0usize;
    while local_tile < strip_len {
        let tile_end = (local_tile + ROW_MAJOR_TILE_ROWS).min(strip_len);
        for c in 0..n_cols {
            let mapper = &ctx.mappers[c];
            let max_local_r = match first_err {
                Some((err_r, _, _)) => (*err_r).saturating_sub(strip_start).min(tile_end),
                None => tile_end,
            };
            match ctx.col_modes[c] {
                ColumnWriteMode::Trivial => {
                    for lr in local_tile..max_local_r {
                        let r = strip_start + lr;
                        let val = data[r * n_cols + c].to_f64();
                        if let Err(err) = mapper.value_to_bin_training(val, row_offset + r) {
                            merge_earliest_error(first_err, Some((r, c, err)));
                            break;
                        }
                    }
                }
                ColumnWriteMode::DenseU4 => {
                    if let DenseSliceMut::U4(dst) = &mut dense_slices[c]
                        && local_tile < max_local_r
                    {
                        debug_assert_eq!(local_tile & 1, 0);
                        let mut lr = local_tile;
                        while lr + 1 < max_local_r {
                            let r0 = strip_start + lr;
                            let r1 = r0 + 1;
                            let b0 = match mapper.value_to_bin_training(
                                data[r0 * n_cols + c].to_f64(),
                                row_offset + r0,
                            ) {
                                Ok(bin) => (bin as u8) & 0x0F,
                                Err(err) => {
                                    merge_earliest_error(first_err, Some((r0, c, err)));
                                    break;
                                }
                            };
                            let b1 = match mapper.value_to_bin_training(
                                data[r1 * n_cols + c].to_f64(),
                                row_offset + r1,
                            ) {
                                Ok(bin) => (bin as u8) & 0x0F,
                                Err(err) => {
                                    merge_earliest_error(first_err, Some((r1, c, err)));
                                    break;
                                }
                            };
                            dst[lr >> 1] = b0 | (b1 << 4);
                            lr += 2;
                        }
                        if lr < max_local_r && lr + 1 == max_local_r {
                            let r0 = strip_start + lr;
                            match mapper.value_to_bin_training(
                                data[r0 * n_cols + c].to_f64(),
                                row_offset + r0,
                            ) {
                                Ok(bin) => {
                                    let byte = &mut dst[lr >> 1];
                                    *byte = (*byte & 0xF0) | ((bin as u8) & 0x0F);
                                }
                                Err(err) => {
                                    merge_earliest_error(first_err, Some((r0, c, err)));
                                }
                            }
                        }
                    }
                }
                ColumnWriteMode::DenseU8 => {
                    if let DenseSliceMut::U8(dst) = &mut dense_slices[c]
                        && local_tile < max_local_r
                    {
                        for (off, dst_slot) in dst[local_tile..max_local_r].iter_mut().enumerate() {
                            let r = strip_start + local_tile + off;
                            let val = data[r * n_cols + c].to_f64();
                            match mapper.value_to_bin_training(val, row_offset + r) {
                                Ok(bin) => *dst_slot = bin as u8,
                                Err(err) => {
                                    merge_earliest_error(first_err, Some((r, c, err)));
                                    break;
                                }
                            }
                        }
                    }
                }
                ColumnWriteMode::DenseU16 => {
                    if let DenseSliceMut::U16(dst) = &mut dense_slices[c]
                        && local_tile < max_local_r
                    {
                        for (off, dst_slot) in dst[local_tile..max_local_r].iter_mut().enumerate() {
                            let r = strip_start + local_tile + off;
                            let val = data[r * n_cols + c].to_f64();
                            match mapper.value_to_bin_training(val, row_offset + r) {
                                Ok(bin) => *dst_slot = bin,
                                Err(err) => {
                                    merge_earliest_error(first_err, Some((r, c, err)));
                                    break;
                                }
                            }
                        }
                    }
                }
                ColumnWriteMode::Sparse { most_freq_bin } => {
                    if let Some(slot) = ctx.sparse_slot_of_col[c] {
                        let out = &mut staged_sparse[slot];
                        for lr in local_tile..max_local_r {
                            let r = strip_start + lr;
                            let val = data[r * n_cols + c].to_f64();
                            match mapper.value_to_bin_training(val, row_offset + r) {
                                Ok(bin) => {
                                    if bin != most_freq_bin {
                                        out.push(((row_offset + r) as u32, bin));
                                    }
                                }
                                Err(err) => {
                                    merge_earliest_error(first_err, Some((r, c, err)));
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        if first_err.is_some() {
            break;
        }
        local_tile = tile_end;
    }
}

fn quantize_col_major_column<T: FloatElement>(
    ctx: &ColMajorQuantCtx<'_>,
    col_slice: &[T],
    writer: &mut ColumnChunkWriter,
    staged_sparse: &mut Vec<(u32, u16)>,
    earliest: &mut Option<IndexedError>,
) -> Result<()> {
    let col = ctx.col;
    let row_offset = ctx.row_offset;
    let mapper = ctx.mapper;
    let limit = ctx.row_limit.min(col_slice.len());
    if writer.is_trivial() {
        for (r, &raw) in col_slice.iter().enumerate().take(limit) {
            if let Err(err) = mapper.value_to_bin_training(raw.to_f64(), row_offset + r) {
                merge_earliest_error(earliest, Some((r, col, err)));
                break;
            }
        }
    } else if writer.is_dense_u4() {
        if let Some(dst) = writer.dense_u4_packed_bytes_mut() {
            let mut r = 0usize;
            if limit > 0 && ((row_offset + r) & 1) == 1 {
                match mapper.value_to_bin_training(col_slice[0].to_f64(), row_offset) {
                    Ok(bin) => {
                        let byte = &mut dst[row_offset >> 1];
                        *byte = (*byte & 0x0F) | (((bin as u8) & 0x0F) << 4);
                    }
                    Err(err) => {
                        merge_earliest_error(earliest, Some((0, col, err)));
                        return Ok(());
                    }
                }
                r = 1;
            }
            while r + 1 < limit {
                let gr0 = row_offset + r;
                let gr1 = gr0 + 1;
                let b0 = match mapper.value_to_bin_training(col_slice[r].to_f64(), gr0) {
                    Ok(bin) => (bin as u8) & 0x0F,
                    Err(err) => {
                        merge_earliest_error(earliest, Some((r, col, err)));
                        return Ok(());
                    }
                };
                let b1 = match mapper.value_to_bin_training(col_slice[r + 1].to_f64(), gr1) {
                    Ok(bin) => (bin as u8) & 0x0F,
                    Err(err) => {
                        merge_earliest_error(earliest, Some((r + 1, col, err)));
                        return Ok(());
                    }
                };
                dst[gr0 >> 1] = b0 | (b1 << 4);
                r += 2;
            }
            if r < limit {
                let gr = row_offset + r;
                match mapper.value_to_bin_training(col_slice[r].to_f64(), gr) {
                    Ok(bin) => {
                        let byte = &mut dst[gr >> 1];
                        *byte = (*byte & 0xF0) | ((bin as u8) & 0x0F);
                    }
                    Err(err) => {
                        merge_earliest_error(earliest, Some((r, col, err)));
                    }
                }
            }
        }
    } else if writer.is_dense_u8() {
        if let Some(dst) = writer.dense_u8_slice_mut(row_offset, col_slice.len())? {
            for (r, &raw) in col_slice.iter().enumerate().take(limit) {
                match mapper.value_to_bin_training(raw.to_f64(), row_offset + r) {
                    Ok(bin) => dst[r] = bin as u8,
                    Err(err) => {
                        merge_earliest_error(earliest, Some((r, col, err)));
                        break;
                    }
                }
            }
        }
    } else if writer.is_dense_u16() {
        if let Some(dst) = writer.dense_u16_slice_mut(row_offset, col_slice.len())? {
            for (r, &raw) in col_slice.iter().enumerate().take(limit) {
                match mapper.value_to_bin_training(raw.to_f64(), row_offset + r) {
                    Ok(bin) => dst[r] = bin,
                    Err(err) => {
                        merge_earliest_error(earliest, Some((r, col, err)));
                        break;
                    }
                }
            }
        }
    } else {
        let mfb = writer.meta().most_freq_bin;
        for (r, &raw) in col_slice.iter().enumerate().take(limit) {
            match mapper.value_to_bin_training(raw.to_f64(), row_offset + r) {
                Ok(bin) => {
                    if bin != mfb {
                        staged_sparse.push(((row_offset + r) as u32, bin));
                    }
                }
                Err(err) => {
                    merge_earliest_error(earliest, Some((r, col, err)));
                    break;
                }
            }
        }
    }
    Ok(())
}

fn validate_csr_pass2<T: FloatElement>(
    view: CsrView<'_, T>,
    row_offset: usize,
    mappers: &[BinMapper],
    pool: &ThreadPool,
) -> Result<()> {
    let n_rows = view.n_rows();
    let n_cols = view.n_cols();
    let indptr = view.indptr();
    let base = indptr[0];
    let indices = view.indices();
    let values = view.values();

    let n_parts = if pool.num_threads() > 1 && view.nnz() >= PARALLEL_CELL_THRESHOLD {
        pool.num_threads().min(n_rows)
    } else {
        1
    };
    let base_rows = n_rows / n_parts;
    let rem_rows = n_rows % n_parts;

    let mut part_res: Vec<(Vec<usize>, Option<IndexedError>)> =
        (0..n_parts).map(|_| (vec![0usize; n_cols], None)).collect();

    let validate_range = |start_r: usize,
                          end_r: usize,
                          exp_counts: &mut [usize],
                          first_err: &mut Option<IndexedError>| {
        'rows: for r in start_r..end_r {
            let r_start = indptr[r] - base;
            let r_end = indptr[r + 1] - base;
            let global_row = row_offset + r;
            for k in r_start..r_end {
                let c = indices[k] as usize;
                let val = values[k].to_f64();
                if let Err(err) = mappers[c].value_to_bin_training(val, global_row) {
                    *first_err = Some((r, c, err));
                    break 'rows;
                }
                exp_counts[c] += 1;
            }
        }
    };

    if n_parts == 1 {
        let (counts, err) = &mut part_res[0];
        validate_range(0, n_rows, counts, err);
    } else {
        parallel_for_each_mut_chunk(pool, &mut part_res, |part_start, chunk| {
            for (off, (counts, err)) in chunk.iter_mut().enumerate() {
                let p = part_start + off;
                let start_r = p * base_rows + p.min(rem_rows);
                let len_r = base_rows + usize::from(p < rem_rows);
                validate_range(start_r, start_r + len_r, counts, err);
            }
        });
    }

    let mut earliest: Option<IndexedError> = None;
    for (_, err) in &mut part_res {
        merge_earliest_error(&mut earliest, err.take());
    }

    // Check omitted `0.0` legality for any column that rejects `0.0` (rare categorical edge case).
    for (c, mapper) in mappers.iter().enumerate() {
        if mapper.value_to_bin_training(0.0, row_offset).is_err() {
            let total_exp: usize = part_res.iter().map(|(counts, _)| counts[c]).sum();
            if total_exp < n_rows {
                let target = c as u32;
                let row_limit = earliest.as_ref().map_or(n_rows, |&(br, _, _)| br + 1);
                for r in 0..row_limit {
                    let r_start = indptr[r] - base;
                    let r_end = indptr[r + 1] - base;
                    if indices[r_start..r_end].binary_search(&target).is_err()
                        && let Err(err) = mapper.value_to_bin_training(0.0, row_offset + r)
                    {
                        merge_earliest_error(&mut earliest, Some((r, c, err)));
                        break;
                    }
                }
            }
        }
    }

    if let Some((_, _, err)) = earliest {
        return Err(err);
    }
    Ok(())
}

fn build_csr_part_csc<T: FloatElement>(
    chunk: CsrView<'_, T>,
    start_r: usize,
    end_r: usize,
    row_offset: usize,
    mappers: &[BinMapper],
    policies: &[CsrColPolicy],
    out: &mut CsrPartCsc,
) {
    let n_cols = chunk.n_cols();
    let indptr = chunk.indptr();
    let base = indptr[0];
    let indices = chunk.indices();
    let values = chunk.values();

    let nnz_start = indptr[start_r] - base;
    let nnz_end = indptr[end_r] - base;
    let part_nnz = nnz_end - nnz_start;

    let mut q_bins = vec![0u16; part_nnz];
    let mut kept_counts = vec![0usize; n_cols];
    let mut explicit_counts = vec![0usize; n_cols];

    'rows: for r in start_r..end_r {
        let r_start = indptr[r] - base;
        let r_end = indptr[r + 1] - base;
        let global_row = row_offset + r;
        for k in r_start..r_end {
            let c = indices[k] as usize;
            let val = values[k].to_f64();
            let bin = match mappers[c].value_to_bin_training(val, global_row) {
                Ok(b) => b,
                Err(err) => {
                    out.first_err = Some((r, c, err));
                    break 'rows;
                }
            };
            q_bins[k - nnz_start] = bin;
            explicit_counts[c] += 1;
            if should_keep_csr_entry(policies[c], bin) {
                kept_counts[c] += 1;
            }
        }
    }

    out.explicit_counts = explicit_counts;
    if out.first_err.is_some() {
        return;
    }

    let mut col_offsets = Vec::with_capacity(n_cols + 1);
    let mut acc = 0usize;
    col_offsets.push(0);
    for &cnt in &kept_counts {
        acc += cnt;
        col_offsets.push(acc);
    }

    let mut cursor = col_offsets[..n_cols].to_vec();
    let mut entries = vec![(0u32, 0u16); acc];

    for r in start_r..end_r {
        let global_row_u32 = (row_offset + r) as u32;
        let r_start = indptr[r] - base;
        let r_end = indptr[r + 1] - base;
        for k in r_start..r_end {
            let c = indices[k] as usize;
            let bin = q_bins[k - nnz_start];
            if should_keep_csr_entry(policies[c], bin) {
                let pos = cursor[c];
                entries[pos] = (global_row_u32, bin);
                cursor[c] = pos + 1;
            }
        }
    }

    out.col_offsets = col_offsets;
    out.entries = entries;
}

fn check_csr_omitted_zeros<T: FloatElement>(
    chunk: CsrView<'_, T>,
    row_offset: usize,
    mappers: &[BinMapper],
    parts: &[CsrPartCsc],
    earliest: &mut Option<IndexedError>,
) {
    let chunk_rows = chunk.n_rows();
    let indptr = chunk.indptr();
    let base = indptr[0];
    let indices = chunk.indices();

    for (c, mapper) in mappers.iter().enumerate() {
        if mapper.value_to_bin_training(0.0, row_offset).is_err() {
            let total_exp: usize = parts
                .iter()
                .map(|p| p.explicit_counts.get(c).copied().unwrap_or(0))
                .sum();
            if total_exp < chunk_rows {
                let target = c as u32;
                let row_limit = earliest.as_ref().map_or(chunk_rows, |&(br, _, _)| br + 1);
                for r in 0..row_limit {
                    let r_start = indptr[r] - base;
                    let r_end = indptr[r + 1] - base;
                    if indices[r_start..r_end].binary_search(&target).is_err()
                        && let Err(err) = mapper.value_to_bin_training(0.0, row_offset + r)
                    {
                        merge_earliest_error(earliest, Some((r, c, err)));
                        break;
                    }
                }
            }
        }
    }
}

fn emit_constant_sparse_range(
    writer: &mut ColumnChunkWriter,
    row_offset: usize,
    count: usize,
    bin: u16,
) -> Result<()> {
    let mut batch = [(0u32, 0u16); 256];
    let mut cur = row_offset as u32;
    let end = (row_offset + count) as u32;
    while cur < end {
        let len = ((end - cur) as usize).min(batch.len());
        for (i, slot) in batch.iter_mut().take(len).enumerate() {
            *slot = (cur + i as u32, bin);
        }
        writer.extend_non_default(&batch[..len])?;
        cur += len as u32;
    }
    Ok(())
}

fn scatter_csr_sparse_diff_default(
    writer: &mut ColumnChunkWriter,
    col: usize,
    row_offset: usize,
    chunk_rows: usize,
    default_bin: u16,
    most_freq_bin: u16,
    parts: &[CsrPartCsc],
) -> Result<()> {
    let mut batch = [(0u32, 0u16); 256];
    let mut batch_len = 0usize;
    let mut cursor_row = row_offset as u32;
    let end_row = (row_offset + chunk_rows) as u32;

    for part in parts {
        let lo = part.col_offsets[col];
        let hi = part.col_offsets[col + 1];
        for &(exp_row, exp_bin) in &part.entries[lo..hi] {
            while cursor_row < exp_row {
                batch[batch_len] = (cursor_row, default_bin);
                batch_len += 1;
                if batch_len == batch.len() {
                    writer.extend_non_default(&batch)?;
                    batch_len = 0;
                }
                cursor_row += 1;
            }
            if exp_bin != most_freq_bin {
                batch[batch_len] = (exp_row, exp_bin);
                batch_len += 1;
                if batch_len == batch.len() {
                    writer.extend_non_default(&batch)?;
                    batch_len = 0;
                }
            }
            cursor_row = exp_row + 1;
        }
    }

    while cursor_row < end_row {
        batch[batch_len] = (cursor_row, default_bin);
        batch_len += 1;
        if batch_len == batch.len() {
            writer.extend_non_default(&batch)?;
            batch_len = 0;
        }
        cursor_row += 1;
    }

    if batch_len > 0 {
        writer.extend_non_default(&batch[..batch_len])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::DoubleIndexBuf;
    use crate::binning::BinLookup;
    use crate::dataset::FeatureColumn;
    use crate::partition::{DataPartition, FeatureSplit, SplitDecision, SplitKind};
    use crate::rng::Xoshiro256PlusPlus;
    use crate::synthetic::{SyntheticDataset, SyntheticSpec, WorkloadKind, WorkloadScale};

    const RESERVOIR_TEST_STREAM_ID: u64 = 0x5245_5345_5256_4F49;

    fn assert_send_sync<T: Send + Sync>() {}

    fn dense_to_col_major<T: Copy>(row_major: &[T], n_rows: usize, n_cols: usize) -> Vec<T> {
        let mut out = Vec::with_capacity(row_major.len());
        for c in 0..n_cols {
            for r in 0..n_rows {
                out.push(row_major[r * n_cols + c]);
            }
        }
        out
    }

    fn dense_to_csr<T: FloatElement>(
        row_major: &[T],
        n_rows: usize,
        n_cols: usize,
    ) -> (Vec<usize>, Vec<u32>, Vec<T>) {
        let mut indptr = Vec::with_capacity(n_rows + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        indptr.push(0);
        for r in 0..n_rows {
            let row = &row_major[r * n_cols..(r + 1) * n_cols];
            for (c, &val) in row.iter().enumerate() {
                let v = val.to_f64();
                if v.is_nan() || v != 0.0 {
                    indices.push(c as u32);
                    values.push(val);
                }
            }
            indptr.push(values.len());
        }
        (indptr, indices, values)
    }

    fn find_unsampled_row(n_rows: usize, k: usize, seed: u64) -> usize {
        let mut rng = Xoshiro256PlusPlus::from_seed(seed).fork_stream(RESERVOIR_TEST_STREAM_ID);
        let mut in_reservoir = vec![false; n_rows];
        for flag in in_reservoir.iter_mut().take(k.min(n_rows)) {
            *flag = true;
        }
        let mut slots: Vec<usize> = (0..k.min(n_rows)).collect();
        for global_row in k..n_rows {
            let s = rng.next_usize_below(global_row + 1);
            if s < k {
                in_reservoir[slots[s]] = false;
                slots[s] = global_row;
                in_reservoir[global_row] = true;
            }
        }
        (k..n_rows)
            .rev()
            .find(|&r| !in_reservoir[r])
            .expect("expected at least one unsampled tail row")
    }

    fn assert_columns_64b_aligned(ds: &QuantizedDataset) {
        for col in ds.columns() {
            match col {
                FeatureColumn::Trivial { .. } => {
                    assert_eq!(col.memory_bytes(), 0);
                }
                FeatureColumn::DenseU4 { packed_bins, .. } => {
                    assert_eq!((packed_bins.as_ptr() as usize) % 64, 0);
                }
                FeatureColumn::DenseU8 { bins } => {
                    assert_eq!((bins.as_ptr() as usize) % 64, 0);
                }
                FeatureColumn::DenseU16 { bins } => {
                    assert_eq!((bins.as_ptr() as usize) % 64, 0);
                }
                FeatureColumn::SparseU8 {
                    row_indices, bins, ..
                } => {
                    assert_eq!((row_indices.as_ptr() as usize) % 64, 0);
                    assert_eq!((bins.as_ptr() as usize) % 64, 0);
                }
                FeatureColumn::SparseU16 {
                    row_indices, bins, ..
                } => {
                    assert_eq!((row_indices.as_ptr() as usize) % 64, 0);
                    assert_eq!((bins.as_ptr() as usize) % 64, 0);
                }
            }
        }
    }

    fn stream_in_chunks(
        view: RowBlockView<'_>,
        chunk_sizes: &[usize],
        feature_kinds: &[FeatureKind],
        binning: BinningConfig,
        determinism: DeterminismConfig,
        pool: &ThreadPool,
    ) -> Result<(QuantizedDataset, BinMappers)> {
        let n_rows = view.n_rows();
        let mut builder =
            StreamingRowBlockBuilder::try_new(feature_kinds.to_vec(), binning, determinism)?;

        let mut start = 0usize;
        let mut step_idx = 0usize;
        while start < n_rows {
            let step = chunk_sizes[step_idx % chunk_sizes.len()].max(1);
            let end = (start + step).min(n_rows);
            builder.push_pass1(view.slice_rows(start..end)?, pool)?;
            start = end;
            step_idx += 1;
        }
        assert_eq!(builder.total_rows(), n_rows);

        let mut quantizer = builder.finish_pass1(pool)?;
        assert_eq!(quantizer.total_rows(), n_rows);
        assert_eq!(quantizer.written_rows(), 0);
        assert_eq!(quantizer.remaining_rows(), n_rows);

        let mut start = 0usize;
        let mut step_idx = 0usize;
        while start < n_rows {
            let step = chunk_sizes[step_idx % chunk_sizes.len()].max(1);
            let end = (start + step).min(n_rows);
            quantizer.push_pass2(view.slice_rows(start..end)?, pool)?;
            start = end;
            step_idx += 1;
        }
        assert_eq!(quantizer.written_rows(), n_rows);
        assert_eq!(quantizer.remaining_rows(), 0);

        quantizer.finish()
    }

    #[test]
    fn streaming_types_are_send_and_sync() {
        assert_send_sync::<StreamingRowBlockBuilder>();
        assert_send_sync::<StreamingQuantizer>();
    }

    #[test]
    fn t07_unsampled_nan_and_rare_category_allocate_missing_bin_without_zero_corruption() {
        #[cfg(miri)]
        const N: usize = 96;
        #[cfg(not(miri))]
        const N: usize = 5_000;

        const K: usize = 16;
        let seed = 0xDEAD_BEEF_1234_u64;
        let unsampled_row = find_unsampled_row(N, K, seed);

        let kinds = vec![
            FeatureKind::Numerical,
            FeatureKind::Categorical { cardinality: 32 },
        ];
        let binning = BinningConfig {
            max_bin: 32,
            min_data_in_bin: 2,
            subsample_for_bin: K,
            sparse_threshold: 0.9,
            ..BinningConfig::default()
        };
        let det = DeterminismConfig {
            seed,
            deterministic: true,
            ..DeterminismConfig::default()
        };

        let mut rm = Vec::with_capacity(N * 2);
        for r in 0..N {
            let x0 = ((r % 11) as f64) - 5.0;
            let x1 = (r % 3) as f64;
            rm.push(x0);
            rm.push(x1);
        }
        // Place the ONLY NaN (col 0) and ONLY occurrence of cat 27 (col 1) on an unsampled tail row.
        rm[unsampled_row * 2] = f64::NAN;
        rm[unsampled_row * 2 + 1] = 27.0;

        let cm = dense_to_col_major(&rm, N, 2);
        let (indptr, indices, values) = dense_to_csr(&rm, N, 2);

        let pool = ThreadPool::new(2).unwrap();
        let rm_view = RowMajorView::try_new(&rm, N, 2).unwrap();
        let cm_view = ColMajorView::try_new(&cm, N, 2).unwrap();
        let csr_view = CsrView::try_new(N, 2, &indptr, &indices, &values).unwrap();

        let (ds_rm, m_rm) =
            stream_in_chunks(rm_view.into(), &[1, 7, 13, 64], &kinds, binning, det, &pool).unwrap();
        let (ds_cm, m_cm) =
            stream_in_chunks(cm_view.into(), &[5, 19, 37], &kinds, binning, det, &pool).unwrap();
        let (ds_csr, m_csr) =
            stream_in_chunks(csr_view.into(), &[3, 17, 41], &kinds, binning, det, &pool).unwrap();

        assert_eq!(m_rm, m_cm);
        assert_eq!(m_rm, m_csr);
        assert_eq!(ds_rm, ds_cm);
        assert_eq!(ds_rm, ds_csr);

        // Numerical col 0: NaN on unsampled row MUST allocate missing_bin (NEVER mapped to default_bin!).
        let mb0 = m_rm[0].missing_bin().expect("col 0 must have missing_bin");
        assert!(m_rm[0].has_missing());
        assert_eq!(mb0, m_rm[0].num_bins() - 1);
        assert_ne!(mb0, m_rm[0].default_bin());
        assert_eq!(ds_rm.bin_at(unsampled_row, 0).unwrap(), mb0);

        // Categorical col 1: unsampled cat 27 MUST trigger missing_bin and route cleanly to it.
        let mb1 = m_rm[1].missing_bin().expect("col 1 must have missing_bin");
        assert!(m_rm[1].has_missing());
        assert_eq!(mb1, m_rm[1].num_bins() - 1);
        assert_eq!(ds_rm.bin_at(unsampled_row, 1).unwrap(), mb1);
    }

    #[test]
    fn t09_streaming_invariance_triad_threads_chunks_formats_and_csr_mfb_ne_default() {
        #[cfg(miri)]
        const N: usize = 160;
        #[cfg(not(miri))]
        const N: usize = 1_200;

        let kinds = vec![
            FeatureKind::Numerical, // 0: DenseU8 mixed values + -0.0 + subnormals + NaN
            FeatureKind::Numerical, // 1: SparseU8 with most_freq_bin == default_bin (0.0)
            FeatureKind::Numerical, // 2: SparseU8 with most_freq_bin != default_bin (5.0 dominant)
            FeatureKind::Categorical { cardinality: 8 }, // 3: SparseU8 categorical with most_freq_bin != default_bin (cat 3 dominant)
            FeatureKind::Numerical,                      // 4: Trivial constant (42.0)
            FeatureKind::Numerical,                      // 5: Trivial all-NaN
            FeatureKind::Categorical { cardinality: 12 }, // 6: DenseU8 categorical with rare folding + -0.0 + <0 + NaN
        ];
        let n_cols = kinds.len();

        let mut rm_f32 = vec![0.0f32; N * n_cols];
        for r in 0..N {
            let base = r * n_cols;

            // Col 0: DenseU8 numerical with mixed signs, -0.0, subnormals, and occasional NaN.
            rm_f32[base] = if r % 23 == 0 {
                f32::NAN
            } else if r % 19 == 0 {
                -0.0
            } else if r % 17 == 0 {
                1.4e-45_f32
            } else if r % 13 == 0 {
                -1.4e-45_f32
            } else {
                ((r % 31) as f32 - 15.0) * 0.5
            };

            // Col 1: SparseU8 with ~88% exact 0.0 -> most_freq_bin == default_bin.
            rm_f32[base + 1] = if r % 16 == 1 {
                -3.5
            } else if r % 16 == 2 {
                7.25
            } else if r % 32 == 3 {
                f32::NAN
            } else if r % 8 == 0 {
                -0.0
            } else {
                0.0
            };

            // Col 2: CRITICAL CSR CASE — ~84% value 5.0, ~10% 0.0, ~6% -5.0/NaN
            // -> default_bin != most_freq_bin AND sparse_rate >= sparse_threshold!
            rm_f32[base + 2] = if r % 10 == 0 {
                0.0
            } else if r % 25 == 1 {
                -5.0
            } else if r % 50 == 2 {
                f32::NAN
            } else {
                5.0
            };

            // Col 3: CRITICAL CSR CATEGORICAL CASE — ~85% cat 3, ~10% cat 0, ~5% cat 1.
            rm_f32[base + 3] = if r % 10 == 0 {
                0.0
            } else if r % 20 == 3 {
                1.0
            } else {
                3.0
            };

            // Col 4: Trivial constant.
            rm_f32[base + 4] = 42.0;

            // Col 5: Trivial all-NaN.
            rm_f32[base + 5] = f32::NAN;

            // Col 6: DenseU8 categorical with -0.0 (cat 0), negative missing, NaN, and rare cat 11.
            rm_f32[base + 6] = if r == N - 1 {
                11.0
            } else if r % 15 == 0 {
                -1.0
            } else if r % 17 == 0 {
                f32::NAN
            } else if r % 9 == 0 {
                -0.0
            } else {
                (r % 5) as f32
            };
        }

        let rm_f64: Vec<f64> = rm_f32.iter().map(|&x| f64::from(x)).collect();
        let cm_f32 = dense_to_col_major(&rm_f32, N, n_cols);
        let cm_f64 = dense_to_col_major(&rm_f64, N, n_cols);
        let (indptr, indices, csr_f32_vals) = dense_to_csr(&rm_f32, N, n_cols);
        let csr_f64_vals: Vec<f64> = csr_f32_vals.iter().map(|&x| f64::from(x)).collect();

        let binning = BinningConfig {
            max_bin: 32,
            min_data_in_bin: 3,
            subsample_for_bin: N / 2,
            sparse_threshold: 0.7,
            ..BinningConfig::default()
        };
        let det = DeterminismConfig {
            seed: 999,
            deterministic: true,
            ..DeterminismConfig::default()
        };

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();

        let rm_f32_view = RowMajorView::try_new(&rm_f32, N, n_cols).unwrap();
        let rm_f64_view = RowMajorView::try_new(&rm_f64, N, n_cols).unwrap();
        let cm_f32_view = ColMajorView::try_new(&cm_f32, N, n_cols).unwrap();
        let cm_f64_view = ColMajorView::try_new(&cm_f64, N, n_cols).unwrap();
        let csr_f32_view = CsrView::try_new(N, n_cols, &indptr, &indices, &csr_f32_vals).unwrap();
        let csr_f64_view = CsrView::try_new(N, n_cols, &indptr, &indices, &csr_f64_vals).unwrap();

        // Baseline: 1 giant block, 1 thread, RowMajorF32.
        let (ds_base, m_base) =
            stream_in_chunks(rm_f32_view.into(), &[N], &kinds, binning, det, &pool1).unwrap();

        // Assert our test actually exercises every intended column layout and CSR edge case!
        assert!(!ds_base.column(0).unwrap().is_sparse());
        assert!(!ds_base.column(0).unwrap().is_trivial());
        assert!(ds_base.column(1).unwrap().is_sparse());
        assert_eq!(
            ds_base.column_meta(1).unwrap().most_freq_bin,
            ds_base.column_meta(1).unwrap().default_bin
        );
        assert!(ds_base.column(2).unwrap().is_sparse());
        assert_ne!(
            ds_base.column_meta(2).unwrap().most_freq_bin,
            ds_base.column_meta(2).unwrap().default_bin
        );
        assert!(ds_base.column(3).unwrap().is_sparse());
        assert_ne!(
            ds_base.column_meta(3).unwrap().most_freq_bin,
            ds_base.column_meta(3).unwrap().default_bin
        );
        assert!(ds_base.column(4).unwrap().is_trivial());
        assert!(ds_base.column(5).unwrap().is_trivial());
        assert!(!ds_base.column(6).unwrap().is_sparse());
        assert_columns_64b_aligned(&ds_base);

        // (a) Irregular chunk sizes (1, 7, 13, 64, 513) on 1T and 4T.
        let irregular = [1usize, 7, 13, 64, 513];
        let (ds_chunks_1t, m_chunks_1t) =
            stream_in_chunks(rm_f32_view.into(), &irregular, &kinds, binning, det, &pool1).unwrap();
        let (ds_chunks_4t, m_chunks_4t) =
            stream_in_chunks(rm_f32_view.into(), &irregular, &kinds, binning, det, &pool4).unwrap();
        assert_eq!(m_chunks_1t, m_base);
        assert_eq!(ds_chunks_1t, ds_base);
        assert_eq!(m_chunks_4t, m_base);
        assert_eq!(ds_chunks_4t, ds_base);

        // (b) Format invariance across RowMajorF64, ColMajorF32/F64 (unstrided + strided),
        //     and CsrF32/F64 (single giant block + irregular blocks) on 1T and 4T!
        for (label, view, chunks) in [
            (
                "RowMajorF64-giant",
                RowBlockView::from(rm_f64_view),
                &[N][..],
            ),
            (
                "RowMajorF64-chunks",
                RowBlockView::from(rm_f64_view),
                &irregular[..],
            ),
            (
                "ColMajorF32-giant",
                RowBlockView::from(cm_f32_view),
                &[N][..],
            ),
            (
                "ColMajorF32-strided",
                RowBlockView::from(cm_f32_view),
                &irregular[..],
            ),
            (
                "ColMajorF64-strided",
                RowBlockView::from(cm_f64_view),
                &[1, 13, 65][..],
            ),
            ("CsrF32-giant", RowBlockView::from(csr_f32_view), &[N][..]),
            (
                "CsrF32-chunks",
                RowBlockView::from(csr_f32_view),
                &irregular[..],
            ),
            (
                "CsrF64-chunks",
                RowBlockView::from(csr_f64_view),
                &[1, 7, 13, 64][..],
            ),
        ] {
            let (ds1, m1) = stream_in_chunks(view, chunks, &kinds, binning, det, &pool1).unwrap();
            let (ds4, m4) = stream_in_chunks(view, chunks, &kinds, binning, det, &pool4).unwrap();
            assert_eq!(m1, m_base, "mappers mismatch (1T) for {label}");
            assert_eq!(ds1, ds_base, "dataset mismatch (1T) for {label}");
            assert_eq!(m4, m_base, "mappers mismatch (4T) for {label}");
            assert_eq!(ds4, ds_base, "dataset mismatch (4T) for {label}");
            assert_columns_64b_aligned(&ds4);
        }

        // Also test CSR with explicit 0.0/-0.0 entries mixed in -> bit-identical to dense!
        let mut exp_indptr = Vec::with_capacity(N + 1);
        let mut exp_indices = Vec::new();
        let mut exp_values = Vec::new();
        exp_indptr.push(0);
        for r in 0..N {
            let row = &rm_f32[r * n_cols..(r + 1) * n_cols];
            for (c, &val) in row.iter().enumerate() {
                if val.is_nan() || val != 0.0 || (r % 4 == 0 && c == 2) {
                    exp_indices.push(c as u32);
                    exp_values.push(if val == 0.0 { -0.0 } else { val });
                }
            }
            exp_indptr.push(exp_values.len());
        }
        let exp_csr = CsrView::try_new(N, n_cols, &exp_indptr, &exp_indices, &exp_values).unwrap();
        let (ds_exp, m_exp) =
            stream_in_chunks(exp_csr.into(), &[11, 53], &kinds, binning, det, &pool4).unwrap();
        assert_eq!(m_exp, m_base);
        assert_eq!(ds_exp, ds_base);
    }

    #[test]
    fn t09_sparse_u16_csr_with_most_freq_ne_default_and_all_zero_csr_chunk() {
        // Construct > 256 bins (`SparseU16`) where `most_freq_bin != default_bin`,
        // plus an all-zero trailing CSR block (`nnz == 0`).
        const NUM_DISTINCT_LOW: usize = 260;
        const EXTRA_DOMINANT: usize = 1_100;
        const ZERO_TAIL: usize = 20;
        const N: usize = NUM_DISTINCT_LOW + EXTRA_DOMINANT + ZERO_TAIL;

        let mut rm = Vec::with_capacity(N * 2);
        for i in 0..NUM_DISTINCT_LOW {
            // Distinct negative and positive values around 0.0.
            rm.push((i as f64) - 10.0);
            rm.push(if i % 5 == 0 { 0.0 } else { 9.0 });
        }
        for _ in 0..EXTRA_DOMINANT {
            rm.push(5_000.0);
            rm.push(9.0);
        }
        for _ in 0..ZERO_TAIL {
            rm.push(0.0);
            rm.push(0.0);
        }

        let kinds = vec![FeatureKind::Numerical, FeatureKind::Numerical];
        let binning = BinningConfig {
            max_bin: 300,
            min_data_in_bin: 1,
            subsample_for_bin: N,
            sparse_threshold: 0.7,
            ..BinningConfig::default()
        };
        let det = DeterminismConfig {
            seed: 7,
            deterministic: true,
            ..DeterminismConfig::default()
        };

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let rm_view = RowMajorView::try_new(&rm, N, 2).unwrap();
        let (indptr, indices, values) = dense_to_csr(&rm, N, 2);
        let csr_view = CsrView::try_new(N, 2, &indptr, &indices, &values).unwrap();

        let (ds_rm, m_rm) =
            QuantizedDataset::from_row_major_f64(rm_view, &kinds, &binning, &det, &pool1).unwrap();
        assert!(matches!(
            ds_rm.column(0).unwrap(),
            FeatureColumn::SparseU16 { .. }
        ));
        assert!(ds_rm.column_meta(0).unwrap().num_bins > 256);
        assert_ne!(
            ds_rm.column_meta(0).unwrap().most_freq_bin,
            ds_rm.column_meta(0).unwrap().default_bin
        );

        // Stream CSR with an explicit split right before ZERO_TAIL so the last CSR chunk has nnz == 0!
        let mut builder = StreamingRowBlockBuilder::try_new(kinds.clone(), binning, det).unwrap();
        let head = csr_view.slice_rows(0..N - ZERO_TAIL).unwrap();
        let tail = csr_view.slice_rows(N - ZERO_TAIL..N).unwrap();
        assert_eq!(tail.nnz(), 0);

        builder.push_pass1(head.into(), &pool4).unwrap();
        builder.push_pass1(tail.into(), &pool4).unwrap();
        let mut quantizer = builder.finish_pass1(&pool4).unwrap();
        quantizer.push_pass2(head.into(), &pool4).unwrap();
        quantizer.push_pass2(tail.into(), &pool4).unwrap();
        let (ds_csr, m_csr) = quantizer.finish().unwrap();

        assert_eq!(m_csr, m_rm);
        assert_eq!(ds_csr, ds_rm);
        assert_columns_64b_aligned(&ds_csr);
    }

    #[test]
    fn t10_t11_ultra_sparse_zero_dummy_pairs_and_sliced_csr_nonzero_base() {
        #[cfg(miri)]
        const N: usize = 256;
        #[cfg(not(miri))]
        const N: usize = 100_000;

        let mut indptr = Vec::with_capacity(N + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        indptr.push(0);
        for r in 0..N {
            if r == 0 {
                indices.push(0u32);
                values.push(-10.0f32);
            } else if r == N - 1 {
                indices.push(0u32);
                values.push(10.0f32);
            }
            indptr.push(values.len());
        }

        let csr_view = CsrView::try_new(N, 1, &indptr, &indices, &values).unwrap();
        let binning = BinningConfig {
            max_bin: 16,
            min_data_in_bin: 1,
            subsample_for_bin: N,
            sparse_threshold: 0.7,
            ..BinningConfig::default()
        };
        let det = DeterminismConfig {
            seed: 123,
            deterministic: true,
            ..DeterminismConfig::default()
        };
        let pool = ThreadPool::new(2).unwrap();

        // Stream in 3 slices where middle and final slices have non-zero `indptr[0]` base offsets.
        let s0 = csr_view.slice_rows(0..1).unwrap();
        let s1 = csr_view.slice_rows(1..N - 1).unwrap();
        let s2 = csr_view.slice_rows(N - 1..N).unwrap();
        assert_eq!(s0.base_offset(), 0);
        assert_eq!(s1.base_offset(), 1);
        assert_eq!(s1.nnz(), 0);
        assert_eq!(s2.base_offset(), 1);

        let mut builder =
            StreamingRowBlockBuilder::try_new(vec![FeatureKind::Numerical], binning, det).unwrap();
        builder.push_pass1(s0.into(), &pool).unwrap();
        builder.push_pass1(s1.into(), &pool).unwrap();
        builder.push_pass1(s2.into(), &pool).unwrap();
        let mut quantizer = builder.finish_pass1(&pool).unwrap();
        quantizer.push_pass2(s0.into(), &pool).unwrap();
        quantizer.push_pass2(s1.into(), &pool).unwrap();
        quantizer.push_pass2(s2.into(), &pool).unwrap();
        let (ds, _) = quantizer.finish().unwrap();

        let col = ds.column(0).unwrap();
        assert!(matches!(col, FeatureColumn::SparseU8 { .. }));
        assert_eq!(
            col.nnz(),
            2,
            "must store exact 2 entries with zero dummy gap pairs"
        );
        assert_eq!(col.payload_bytes(), 2 * (4 + 1));
        assert_columns_64b_aligned(&ds);

        let default_bin = ds.column_meta(0).unwrap().default_bin;
        assert_eq!(ds.bin_at(0, 0).unwrap(), 0);
        assert_eq!(ds.bin_at(1, 0).unwrap(), default_bin);
        assert_eq!(ds.bin_at(N / 2, 0).unwrap(), default_bin);
        assert_eq!(ds.bin_at(N - 2, 0).unwrap(), default_bin);
        assert_eq!(ds.bin_at(N - 1, 0).unwrap(), 2);
    }

    #[test]
    fn streaming_quantizer_try_from_mappers_and_unseen_missing_rejection() {
        let pool = ThreadPool::new(2).unwrap();
        let kinds = vec![
            FeatureKind::Numerical,
            FeatureKind::Categorical { cardinality: 6 },
        ];
        // Training data has NO NaN in col 0 and NO category 0 (only cats 1, 2) in col 1.
        let mut train = Vec::new();
        for r in 0..40 {
            train.push((r % 10) as f64);
            train.push(if r % 2 == 0 { 1.0 } else { 2.0 });
        }
        let binning = BinningConfig {
            max_bin: 16,
            min_data_in_bin: 2,
            subsample_for_bin: 64,
            ..BinningConfig::default()
        };
        let det = DeterminismConfig::default();
        let train_view = RowMajorView::try_new(&train, 40, 2).unwrap();
        let (_, mappers) =
            QuantizedDataset::from_row_major_f64(train_view, &kinds, &binning, &det, &pool)
                .unwrap();

        assert!(!mappers[0].has_missing());
        assert!(!mappers[1].has_missing());
        assert_eq!(
            mappers[0].lookup(f64::NAN).unwrap(),
            BinLookup::UnseenMissing
        );
        assert_eq!(mappers[1].lookup(0.0).unwrap(), BinLookup::UnseenMissing);

        // 1-pass validation stream on valid data succeeds with different row count (12 != 40).
        let mut val = Vec::new();
        for r in 0..12 {
            val.push(((r + 3) % 10) as f64);
            val.push(if r % 3 == 0 { 1.0 } else { 2.0 });
        }
        let val_view = RowMajorView::try_new(&val, 12, 2).unwrap();
        let mut q =
            StreamingQuantizer::try_from_mappers(mappers.clone(), 12, binning.sparse_threshold)
                .unwrap();
        q.push_pass2(val_view.slice_rows(0..5).unwrap().into(), &pool)
            .unwrap();
        q.push_pass2(val_view.slice_rows(5..12).unwrap().into(), &pool)
            .unwrap();
        let (val_ds, _) = q.finish().unwrap();
        assert_eq!(val_ds.n_rows(), 12);
        for r in 0..12 {
            assert_eq!(
                val_ds.bin_at(r, 0).unwrap(),
                mappers[0].value_to_bin(val[r * 2]).unwrap()
            );
            assert_eq!(
                val_ds.bin_at(r, 1).unwrap(),
                mappers[1].value_to_bin(val[r * 2 + 1]).unwrap()
            );
        }

        // Validation stream containing NaN on missing_bin == None MUST be rejected (not coerced!).
        let mut bad_nan = val.clone();
        bad_nan[4 * 2] = f64::NAN;
        let bad_nan_view = RowMajorView::try_new(&bad_nan, 12, 2).unwrap();
        let mut q_bad =
            StreamingQuantizer::try_from_mappers(mappers.clone(), 12, binning.sparse_threshold)
                .unwrap();
        assert!(matches!(
            q_bad.push_pass2(bad_nan_view.into(), &pool),
            Err(ArborError::InvalidData { .. })
        ));
        assert_eq!(q_bad.written_rows(), 0);

        // CSR validation stream omitting col 1 (implicit category 0, unmapped!) MUST be rejected!
        let csr_omit_cat0 = CsrView::try_new(
            2,
            2,
            &[0, 2, 3],
            &[0, 1, 0], // row 1 omits col 1 -> implicit 0.0!
            &[1.0f64, 1.0, 2.0],
        )
        .unwrap();
        let mut q_csr =
            StreamingQuantizer::try_from_mappers(mappers, 2, binning.sparse_threshold).unwrap();
        assert!(matches!(
            q_csr.push_pass2(csr_omit_cat0.into(), &pool),
            Err(ArborError::InvalidData { .. })
        ));
        assert_eq!(q_csr.written_rows(), 0);
    }

    #[test]
    fn phase_and_runtime_error_rejections_preserve_atomicity() {
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let binning = BinningConfig {
            max_bin: 16,
            min_data_in_bin: 2,
            subsample_for_bin: 64,
            sparse_threshold: 0.75,
            ..BinningConfig::default()
        };
        let det = DeterminismConfig::default();

        // 1. try_new rejections.
        assert!(matches!(
            StreamingRowBlockBuilder::try_new(vec![], binning, det),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            StreamingRowBlockBuilder::try_new(
                vec![FeatureKind::Categorical { cardinality: 0 }],
                binning,
                det
            ),
            Err(ArborError::InvalidConfig {
                field: "cardinality",
                ..
            })
        ));
        assert!(matches!(
            StreamingRowBlockBuilder::try_new(
                vec![FeatureKind::Numerical],
                BinningConfig {
                    max_bin: 1,
                    ..binning
                },
                det
            ),
            Err(ArborError::InvalidConfig {
                field: "max_bin",
                ..
            })
        ));
        assert!(matches!(
            StreamingRowBlockBuilder::try_new(
                vec![FeatureKind::Numerical],
                binning,
                DeterminismConfig {
                    deterministic_row_block_size: 17,
                    ..det
                }
            ),
            Err(ArborError::InvalidConfig {
                field: "deterministic_row_block_size",
                ..
            })
        ));

        // 2. finish_pass1 after 0 blocks rejected.
        let empty_builder =
            StreamingRowBlockBuilder::try_new(vec![FeatureKind::Numerical], binning, det).unwrap();
        assert!(matches!(
            empty_builder.finish_pass1(&pool1),
            Err(ArborError::InvalidData { .. })
        ));

        // 3. Pass 1 column mismatch and ±inf rejection (including strided ColMajor atomicity).
        let kinds = vec![
            FeatureKind::Numerical,
            FeatureKind::Numerical, // trivial constant 7.0
            FeatureKind::Categorical { cardinality: 4 },
        ];
        let mut builder = StreamingRowBlockBuilder::try_new(kinds.clone(), binning, det).unwrap();

        let wrong_cols_data = vec![1.0f64; 8];
        let wrong_cols = RowMajorView::try_new(&wrong_cols_data, 4, 2).unwrap();
        assert!(matches!(
            builder.push_pass1(wrong_cols.into(), &pool4),
            Err(ArborError::ShapeMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));
        assert_eq!(builder.total_rows(), 0);

        // Strided ColMajorView with +inf in later row must fail atomically with 0 rows added.
        #[cfg(miri)]
        const STRIDED_N: usize = 80;
        #[cfg(not(miri))]
        const STRIDED_N: usize = 200;
        let mut cm_bad = vec![1.0f64; STRIDED_N * 3];
        cm_bad[STRIDED_N - 5] = f64::INFINITY;
        let cm_full = ColMajorView::try_new(&cm_bad, STRIDED_N, 3).unwrap();
        let cm_strided = cm_full.slice_rows(10..STRIDED_N).unwrap();
        assert!(cm_strided.contiguous_data().is_none());
        let err = builder.push_pass1(cm_strided.into(), &pool4).unwrap_err();
        assert!(matches!(
            err,
            ArborError::InvalidFloat { index, value, .. }
                if index == STRIDED_N - 15 && value == f64::INFINITY
        ));
        assert_eq!(builder.total_rows(), 0);

        // Push valid Pass 1 (64 rows).
        const N: usize = 64;
        let mut valid_rm = Vec::with_capacity(N * 3);
        for r in 0..N {
            valid_rm.push(if r % 8 == 0 { (r as f64) + 1.0 } else { 0.0 }); // SparseU8
            valid_rm.push(7.0); // Trivial
            valid_rm.push((r % 3) as f64); // DenseU8 categorical
        }
        let valid_view = RowMajorView::try_new(&valid_rm, N, 3).unwrap();
        builder.push_pass1(valid_view.into(), &pool4).unwrap();
        let mut quantizer = builder.finish_pass1(&pool4).unwrap();

        // 4. try_from_mappers rejections (0 rows, bad sparse_threshold).
        assert!(matches!(
            StreamingQuantizer::try_from_mappers(quantizer.mappers().clone(), 0, 0.7),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            StreamingQuantizer::try_from_mappers(quantizer.mappers().clone(), 10, 0.0),
            Err(ArborError::InvalidConfig {
                field: "sparse_threshold",
                ..
            })
        ));

        // 5. Pass 2 rejections: wrong col count, row overflow, ±inf in trivial/sparse/dense,
        //    and atomic retry recovery!
        assert!(matches!(
            quantizer.push_pass2(wrong_cols.into(), &pool4),
            Err(ArborError::ShapeMismatch {
                expected: 3,
                actual: 2,
                ..
            })
        ));

        // Write first 32 rows validly.
        quantizer
            .push_pass2(valid_view.slice_rows(0..32).unwrap().into(), &pool4)
            .unwrap();
        assert_eq!(quantizer.written_rows(), 32);

        // Attempt to write 33 rows (32 + 33 = 65 > 64) -> ShapeMismatch, written_rows stays 32.
        assert!(matches!(
            quantizer.push_pass2(valid_view.slice_rows(0..33).unwrap().into(), &pool4),
            Err(ArborError::ShapeMismatch {
                expected: 64,
                actual: 65,
                ..
            })
        ));
        assert_eq!(quantizer.written_rows(), 32);

        // Attempt to write second half with +inf planted in the TRIVIAL column (col 1)!
        // Must reject across RowMajor, ColMajor, and CSR without mutating sparse col 0!
        let mut bad_half = valid_rm[32 * 3..].to_vec();
        bad_half[5 * 3 + 1] = f64::NEG_INFINITY; // local row 5 -> global row 37, col 1 (Trivial)
        bad_half[20 * 3] = f64::INFINITY; // later error at global row 52, col 0
        let bad_rm = RowMajorView::try_new(&bad_half, 32, 3).unwrap();
        let bad_cm_buf = dense_to_col_major(&bad_half, 32, 3);
        let bad_cm = ColMajorView::try_new(&bad_cm_buf, 32, 3).unwrap();
        let (bi, bj, bv) = dense_to_csr(&bad_half, 32, 3);
        let bad_csr = CsrView::try_new(32, 3, &bi, &bj, &bv).unwrap();

        for bad_block in [
            RowBlockView::from(bad_rm),
            RowBlockView::from(bad_cm),
            RowBlockView::from(bad_csr),
        ] {
            let err = quantizer.push_pass2(bad_block, &pool4).unwrap_err();
            assert!(
                matches!(
                    err,
                    ArborError::InvalidFloat { index: 37, value, .. } if value == f64::NEG_INFINITY
                ),
                "expected earliest InvalidFloat at global row 37, got {err:?}"
            );
            assert_eq!(quantizer.written_rows(), 32);
        }

        // Retry second half with valid rows -> succeeds cleanly and matches 1-shot reference!
        quantizer
            .push_pass2(valid_view.slice_rows(32..64).unwrap().into(), &pool4)
            .unwrap();
        let (ds_recovered, _) = quantizer.finish().unwrap();
        let (ds_ref, _) =
            QuantizedDataset::from_row_major_f64(valid_view, &kinds, &binning, &det, &pool1)
                .unwrap();
        assert_eq!(ds_recovered, ds_ref);

        // 6. finish() with incomplete Pass 2 rows rejected with ShapeMismatch.
        let mut b2 = StreamingRowBlockBuilder::try_new(kinds, binning, det).unwrap();
        b2.push_pass1(valid_view.into(), &pool1).unwrap();
        let mut q2 = b2.finish_pass1(&pool1).unwrap();
        q2.push_pass2(valid_view.slice_rows(0..10).unwrap().into(), &pool1)
            .unwrap();
        assert!(matches!(
            q2.finish(),
            Err(ArborError::ShapeMismatch {
                expected: 64,
                actual: 10,
                ..
            })
        ));
    }

    #[test]
    fn single_column_parallel_streaming_parity() {
        #[cfg(miri)]
        const N: usize = 192;
        #[cfg(not(miri))]
        const N: usize = 10_000;

        let rm: Vec<f32> = (0..N)
            .map(|r| {
                if r % 29 == 0 {
                    f32::NAN
                } else {
                    ((r % 41) as f32) - 20.0
                }
            })
            .collect();
        let (indptr, indices, vals) = dense_to_csr(&rm, N, 1);

        let kinds = [FeatureKind::Numerical];
        let binning = BinningConfig {
            max_bin: 32,
            min_data_in_bin: 3,
            subsample_for_bin: N / 2,
            ..BinningConfig::default()
        };
        let det = DeterminismConfig {
            seed: 55,
            deterministic: true,
            ..DeterminismConfig::default()
        };

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let rm_view = RowMajorView::try_new(&rm, N, 1).unwrap();
        let cm_view = ColMajorView::try_new(&rm, N, 1).unwrap();
        let csr_view = CsrView::try_new(N, 1, &indptr, &indices, &vals).unwrap();

        let (ds_rm_1, m1) =
            QuantizedDataset::from_row_major_f32(rm_view, &kinds, &binning, &det, &pool1).unwrap();
        let (ds_rm_4, m4) =
            QuantizedDataset::from_row_major_f32(rm_view, &kinds, &binning, &det, &pool4).unwrap();
        let (ds_cm_4, _) =
            QuantizedDataset::from_col_major_f32(cm_view, &kinds, &binning, &det, &pool4).unwrap();
        let (ds_csr_4, _) =
            QuantizedDataset::from_csr_f32(csr_view, &kinds, &binning, &det, &pool4).unwrap();

        assert_eq!(m1, m4);
        assert_eq!(ds_rm_1, ds_rm_4);
        assert_eq!(ds_rm_1, ds_cm_4);
        assert_eq!(ds_rm_1, ds_csr_4);
    }

    #[test]
    fn end_to_end_five_canonical_workloads_streaming_and_partitioning() {
        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let binning = BinningConfig {
            max_bin: 64,
            min_data_in_bin: 2,
            subsample_for_bin: 1_024,
            enable_efb: false,
            sparse_threshold: 0.7,
            ..BinningConfig::default()
        };
        let det_true = DeterminismConfig {
            seed: 42,
            deterministic: true,
            deterministic_row_block_size: 32,
        };
        let det_false = DeterminismConfig {
            seed: 42,
            deterministic: false,
            deterministic_row_block_size: 32,
        };

        for kind in WorkloadKind::ALL {
            #[cfg(not(miri))]
            let spec = SyntheticSpec::for_workload(kind, WorkloadScale::Smoke, 2026);
            #[cfg(miri)]
            let spec = SyntheticSpec {
                kind,
                scale: WorkloadScale::Smoke,
                n_rows: 48,
                n_cols: kind.min_cols(),
                seed: 2026,
            };

            let synth = SyntheticDataset::generate(&spec).unwrap();
            let rm_view =
                RowMajorView::try_new(&synth.features, synth.n_rows, synth.n_cols).unwrap();

            // 1. Stream irregularly on 1T vs 4T and compare with QuantizedDataset::from_row_major_f32.
            let (ds_1t, m_1t) = stream_in_chunks(
                rm_view.into(),
                &[13, 67, 251],
                &synth.feature_kinds,
                binning,
                det_true,
                &pool1,
            )
            .unwrap();
            let (ds_4t, m_4t) = stream_in_chunks(
                rm_view.into(),
                &[7, 43, 199],
                &synth.feature_kinds,
                binning,
                det_true,
                &pool4,
            )
            .unwrap();
            let (ds_from, m_from) = QuantizedDataset::from_row_major_f32(
                rm_view,
                &synth.feature_kinds,
                &binning,
                &det_true,
                &pool4,
            )
            .unwrap();

            assert_eq!(m_1t, m_4t, "mappers mismatch on {}", synth.name);
            assert_eq!(
                ds_1t, ds_4t,
                "dataset mismatch (1T vs 4T) on {}",
                synth.name
            );
            assert_eq!(
                m_1t, m_from,
                "mappers mismatch (from_row_major) on {}",
                synth.name
            );
            assert_eq!(
                ds_1t, ds_from,
                "dataset mismatch (from_row_major) on {}",
                synth.name
            );
            assert_columns_64b_aligned(&ds_1t);
            assert!(ds_1t.num_non_trivial_features() > 0);

            // Verify CSR equivalence on WideSparseEfb and CategoricalRich (plus memory compression!).
            if matches!(
                kind,
                WorkloadKind::WideSparseEfb | WorkloadKind::CategoricalRich
            ) {
                let csr = synth.to_csr().unwrap();
                let csr_view = csr.as_view().unwrap();
                let (ds_csr, m_csr) = QuantizedDataset::from_csr_f32(
                    csr_view,
                    &synth.feature_kinds,
                    &binning,
                    &det_true,
                    &pool4,
                )
                .unwrap();
                assert_eq!(m_csr, m_1t, "CSR mappers mismatch on {}", synth.name);
                assert_eq!(ds_csr, ds_1t, "CSR dataset mismatch on {}", synth.name);
            }

            // Memory footprint check on full Smoke scale.
            #[cfg(not(miri))]
            {
                let raw_f32_bytes = synth.n_rows * synth.n_cols * core::mem::size_of::<f32>();
                assert!(
                    ds_1t.column_data_bytes() <= raw_f32_bytes / 3,
                    "{}: expected compressed storage <= {} B, got {} B",
                    synth.name,
                    raw_f32_bytes / 3,
                    ds_1t.column_data_bytes()
                );
                if kind == WorkloadKind::WideSparseEfb {
                    let sparse_cols = ds_1t.columns().iter().filter(|c| c.is_sparse()).count();
                    assert!(
                        sparse_cols > 0,
                        "WideSparseEfb should materialize sparse feature columns"
                    );
                }
            }

            // 2. Partition non-trivial numerical and categorical features via DataPartition::split_feature!
            let non_trivial_feats: Vec<usize> = (0..ds_1t.n_features())
                .filter(|&f| !ds_1t.column_meta(f).unwrap().is_trivial)
                .collect();
            let first_feat = non_trivial_feats[0];
            let second_feat = *non_trivial_feats
                .iter()
                .rev()
                .find(|&&f| f != first_feat)
                .unwrap_or(&first_feat);

            let build_decision = |feat: usize| -> SplitDecision<'static> {
                let meta = ds_1t.column_meta(feat).unwrap();
                match meta.kind {
                    FeatureKind::Numerical => SplitDecision {
                        kind: SplitKind::Numerical {
                            threshold: (meta.num_non_missing_bins() / 2).saturating_sub(1),
                        },
                        missing_bin: meta.missing_bin,
                        default_left: true,
                    },
                    FeatureKind::Categorical { .. } => SplitDecision {
                        kind: SplitKind::CategoricalBitset {
                            left_bitset: &[0x5555_5555_5555_5555; 4],
                        },
                        missing_bin: meta.missing_bin,
                        default_left: false,
                    },
                }
            };

            let dec1 = build_decision(first_feat);
            let dec2 = build_decision(second_feat);
            let split1 = FeatureSplit::new(first_feat, dec1);
            let split2 = FeatureSplit::new(second_feat, dec2);

            // Deterministic 1T vs 4T two-level split must be bit-for-bit identical!
            let mut p1 = DataPartition::try_new(ds_1t.n_rows(), 4).unwrap();
            let mut idx1 = DoubleIndexBuf::try_new(ds_1t.n_rows()).unwrap();
            let (l1, r1) = p1
                .split_feature(
                    &mut idx1,
                    p1.root_range(),
                    &ds_1t,
                    split1,
                    &det_true,
                    &pool1,
                )
                .unwrap();
            let (ll1, lr1) = p1
                .split_feature(&mut idx1, l1, &ds_1t, split2, &det_true, &pool1)
                .unwrap();
            let (rl1, rr1) = p1
                .split_feature(&mut idx1, r1, &ds_1t, split2, &det_true, &pool1)
                .unwrap();

            let mut p4 = DataPartition::try_new(ds_1t.n_rows(), 4).unwrap();
            let mut idx4 = DoubleIndexBuf::try_new(ds_1t.n_rows()).unwrap();
            let (l4, r4) = p4
                .split_feature(
                    &mut idx4,
                    p4.root_range(),
                    &ds_1t,
                    split1,
                    &det_true,
                    &pool4,
                )
                .unwrap();
            let (ll4, lr4) = p4
                .split_feature(&mut idx4, l4, &ds_1t, split2, &det_true, &pool4)
                .unwrap();
            let (rl4, rr4) = p4
                .split_feature(&mut idx4, r4, &ds_1t, split2, &det_true, &pool4)
                .unwrap();

            assert_eq!(
                (l1, r1),
                (l4, r4),
                "root split ranges differ on {}",
                synth.name
            );
            assert_eq!((ll1, lr1, rl1, rr1), (ll4, lr4, rl4, rr4));
            assert_eq!(
                idx1.active(),
                idx4.active(),
                "deterministic 1T vs 4T active indices differ on {}",
                synth.name
            );

            // Verify exact split predicates for every row in all 4 grandchildren.
            for (grandchild, expect_left1, expect_left2) in [
                (ll4, true, true),
                (lr4, true, false),
                (rl4, false, true),
                (rr4, false, false),
            ] {
                for &rid in &idx4.active()[grandchild.as_range()] {
                    let b1 = ds_1t.bin_at(rid as usize, first_feat).unwrap();
                    let b2 = ds_1t.bin_at(rid as usize, second_feat).unwrap();
                    assert_eq!(dec1.eval_bin(b1), expect_left1);
                    assert_eq!(dec2.eval_bin(b2), expect_left2);
                }
            }

            // Non-deterministic fast mode: exact multiset + predicate exactness.
            let mut p_fast = DataPartition::try_new(ds_1t.n_rows(), 4).unwrap();
            let mut idx_fast = DoubleIndexBuf::try_new(ds_1t.n_rows()).unwrap();
            let (lf, rf) = p_fast
                .split_feature(
                    &mut idx_fast,
                    p_fast.root_range(),
                    &ds_1t,
                    split1,
                    &det_false,
                    &pool4,
                )
                .unwrap();
            assert_eq!(lf.len, l1.len);
            assert_eq!(rf.len, r1.len);
            for &rid in &idx_fast.active()[lf.as_range()] {
                assert!(dec1.eval_bin(ds_1t.bin_at(rid as usize, first_feat).unwrap()));
            }
            for &rid in &idx_fast.active()[rf.as_range()] {
                assert!(!dec1.eval_bin(ds_1t.bin_at(rid as usize, first_feat).unwrap()));
            }
            let mut all_sorted = idx_fast.active().to_vec();
            all_sorted.sort_unstable();
            let expected: Vec<u32> = (0..ds_1t.n_rows() as u32).collect();
            assert_eq!(all_sorted, expected);
        }
    }

    #[test]
    fn m4_t02_streaming_dense_u4_and_dense_u16_odd_chunks_1t_vs_4t() {
        // Odd total row count exercises odd-tail zero high nibble + odd chunk row_offset peeling
        // across multi-threaded RowMajor, ColMajor, and CSR Pass-2 streaming!
        #[cfg(miri)]
        const N: usize = 261;
        #[cfg(not(miri))]
        const N: usize = 3_589;

        // Col 0: DenseU4 (16 bins with most_freq_bin > 0 and NaN missing bin == 15)
        // Col 1: DenseU4 (4 bins, binary/ordinal categorical)
        // Col 2: DenseU8 (32 bins)
        // Col 3: DenseU16 (300 bins, dense sparse_rate < 0.70)
        // Col 4: SparseU8 (~85% sparse)
        let kinds = vec![
            FeatureKind::Numerical,
            FeatureKind::Categorical { cardinality: 4 },
            FeatureKind::Numerical,
            FeatureKind::Numerical,
            FeatureKind::Numerical,
        ];
        let n_cols = kinds.len();
        let mut rm = Vec::with_capacity(N * n_cols);
        for r in 0..N {
            // Col 0: 15 distinct finite values (-7..=7) + NaN -> 16 bins; value 0.0 maps to
            // non-zero default_bin/most_freq_bin (~30% < sparse_threshold), forcing non-zero
            // DenseU4 CSR prefill with odd-tail high nibble == 0.
            let c0 = if r % 31 == 0 {
                f64::NAN
            } else if r % 4 == 0 {
                0.0
            } else {
                ((r % 15) as f64) - 7.0
            };
            // Col 1: 4 categories (0..3), cat 2 dominant (~40%).
            let c1 = if r % 5 < 2 { 2.0 } else { (r % 4) as f64 };
            // Col 2: 32 distinct values -> DenseU8.
            let c2 = (r % 32) as f64;
            // Col 3: 300 distinct finite values (or ~260 under Miri? Use 258 so > 256 even under Miri!)
            // Wait: 261 rows with min_data_in_bin = 1 gives 258 distinct values -> DenseU16!
            let c3 = (r % 258) as f64;
            // Col 4: ~86% zeros -> SparseU8.
            let c4 = if r % 7 == 0 {
                ((r % 13) as f64) + 1.0
            } else {
                0.0
            };
            rm.push(c0);
            rm.push(c1);
            rm.push(c2);
            rm.push(c3);
            rm.push(c4);
        }

        let cm = dense_to_col_major(&rm, N, n_cols);
        let (indptr, indices, values) = dense_to_csr(&rm, N, n_cols);

        let binning = BinningConfig {
            max_bin: 300,
            min_data_in_bin: 1,
            subsample_for_bin: N,
            sparse_threshold: 0.70,
            ..BinningConfig::default()
        };
        let det = DeterminismConfig {
            seed: 404,
            deterministic: true,
            ..DeterminismConfig::default()
        };

        let pool1 = ThreadPool::new(1).unwrap();
        let pool4 = ThreadPool::new(4).unwrap();
        let rm_view = RowMajorView::try_new(&rm, N, n_cols).unwrap();
        let cm_view = ColMajorView::try_new(&cm, N, n_cols).unwrap();
        let csr_view = CsrView::try_new(N, n_cols, &indptr, &indices, &values).unwrap();

        let (ds_base, m_base) =
            stream_in_chunks(rm_view.into(), &[N], &kinds, binning, det, &pool1).unwrap();

        // Verify exact layout selection for every column!
        assert!(ds_base.column(0).unwrap().is_dense_u4());
        assert_eq!(ds_base.column_meta(0).unwrap().num_bins, 16);
        assert!(ds_base.column_meta(0).unwrap().most_freq_bin > 0);
        assert_eq!(ds_base.column(0).unwrap().storage_bytes(), N.div_ceil(2));
        if let FeatureColumn::DenseU4 { packed_bins, .. } = ds_base.column(0).unwrap() {
            assert_eq!(packed_bins[N / 2] >> 4, 0, "odd-tail high nibble must be 0");
        }
        assert!(ds_base.column(1).unwrap().is_dense_u4());
        assert!(ds_base.column(2).unwrap().is_dense_u8());
        assert!(ds_base.column(3).unwrap().is_dense_u16());
        assert_eq!(ds_base.column(3).unwrap().storage_bytes(), N * 2);
        assert!(ds_base.column(4).unwrap().is_sparse());
        assert_columns_64b_aligned(&ds_base);

        // Irregular odd chunk sizes forcing odd row_offset peel + parallel 128-row strips!
        let odd_chunks = [1usize, 3, 7, 63, 65, 127, 129, 257];
        for (label, view) in [
            ("RowMajor-odd", RowBlockView::from(rm_view)),
            ("ColMajor-odd", RowBlockView::from(cm_view)),
            ("Csr-odd", RowBlockView::from(csr_view)),
        ] {
            let (ds1, m1) =
                stream_in_chunks(view, &odd_chunks, &kinds, binning, det, &pool1).unwrap();
            let (ds4, m4) =
                stream_in_chunks(view, &odd_chunks, &kinds, binning, det, &pool4).unwrap();
            assert_eq!(m1, m_base, "mappers 1T mismatch for {label}");
            assert_eq!(ds1, ds_base, "dataset 1T mismatch for {label}");
            assert_eq!(m4, m_base, "mappers 4T mismatch for {label}");
            assert_eq!(ds4, ds_base, "dataset 4T mismatch for {label}");
            assert_columns_64b_aligned(&ds4);
        }

        // Also test a 1-row odd chunk followed by a big parallel chunk (> PARALLEL_CELL_THRESHOLD)!
        let (ds_big_4t, _) =
            stream_in_chunks(rm_view.into(), &[1, N - 1], &kinds, binning, det, &pool4).unwrap();
        assert_eq!(ds_big_4t, ds_base);
    }
}
