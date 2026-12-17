# Parallel Runtime, Scratch Arenas & Sample Partitioning

Covers `arborsum_core::parallel`, `arborsum_core::arena`, and `arborsum_core::partition`.

---

## 1. Topology-Aware Thread Discovery (`CpuTopology`)

Modern hybrid desktop and mobile CPUs combine high-frequency P-cores and E-cores sharing an L3 ring alongside low-power off-ring cores lacking L3 cache. Naively sizing a barrier thread pool to `std::thread::available_parallelism()` places worker threads on off-ring cores whose coherence latency inflates every fork-join barrier by an order of magnitude.

On Linux, `CpuTopology::detect()` reads `/sys/devices/system/cpu/` cache-topology sysfs descriptors intersected with the process CPU affinity mask (`sched_getaffinity`):
- Partitions allowed CPUs into `l3_coherent_cpus` (cores attached to the primary shared L3 domain) and `off_ring_cpus`.
- `default_num_threads()` defaults to `l3_coherent_cpus.len()` (e.g., `14` on a 16-CPU hybrid host with 2 off-ring low-power CPUs), while explicit `ParallelismConfig::num_threads = Some(n)` is always honored verbatim without silent clamping.

---

## 2. Spin-Then-Park Scoped Barrier Pool (`ThreadPool`)

Tree boosting executes thousands of microsecond-scale fork-join epochs per second (gradient updates, leaf histogram scans, split evaluation, sample partitioning). Generic work-stealing runtimes incur high wake-up jitter and heap task-boxing allocations.

`ThreadPool` uses:
- **Zero-allocation scoped dispatch:** A type-erased `RawJob { ctx: *const (), run_worker: unsafe fn(*const (), usize) }` is published into an atomic epoch slot with an `EpochGuard` RAII barrier ensuring worker completion (and panic propagation) before the caller's stack frame exits.
- **Spin-then-park synchronization:** Workers busy-spin with `core::hint::spin_loop()` for `DEFAULT_SPIN_ITERS = 2048` iterations (`4` under Miri) between epochs before parking on a condvar/mutex, delivering sub-microsecond hot wake-ups without burning idle CPU when quiescent.
- **Three scheduling primitives:**
  - `for_each_range(len, min_grain, f)` — balanced static contiguous subranges.
  - `for_each_dynamic(len, chunk_size, f)` — atomic fetch-add dynamic work claiming (used for LPT histogram scheduling and tree-parallel forest builds).
  - `broadcast(f)` — thread-indexed parallel invocation (`tid in 0..num_threads`).
- **False-sharing prevention:** Shared atomic counters and per-thread scratch slots are wrapped in `CachePadded<T>` (`#[repr(align(128))]`), spanning two 64-byte cache lines to defeat Intel/AMD L2 adjacent-line spatial prefetchers.

---

## 3. 64-Byte Aligned Arenas (`AlignedVec` & `TrainingScratchArena`)

- **`AlignedVec<T, ALIGN>` (default `ALIGN = 64`):** Allocates via `std::alloc::alloc` with compile-time checked power-of-two alignment, strict-provenance pointer arithmetic (verified under `-Zmiri-strict-provenance`), and panic-safe `Drop`. Zero-initialization is gated by the sealed `Zeroable` trait.
- **`HistogramPool`:** Stores all leaf histogram slots in two contiguous 64-byte aligned buffers (`bins: AlignedVec<HistBin, 64>` and `counts: AlignedVec<u32, 64>`) with per-slot strides rounded to multiples of 16 bins (`256 B` for `HistBin`, `64 B` for `u32`). Safe disjoint mutable access (`get_two_slots_mut`, `get_three_slots_for_subtract`) validates distinct indices upfront before returning non-overlapping slices.
- **`DoubleIndexBuf`:** Holds two 64-byte aligned `u32` arrays (`active` and `scratch`) of length `num_rows`. Leaf `NodeRange { start, len }` describes a contiguous subrange in `active`; partitioning scatters left and right children into `scratch[start..end]` and copies back or swaps without allocating.
- **`OrderedGradBuf`:** Gathers `GradHess` sequentially for the active leaf's row indices (`ordered[i] = all_gh[active[start + i]]`), turning random memory gathers inside every feature's histogram kernel into a single linear pass amortized across all features.

---

## 4. Branchless Scalar & AVX2 Sample Partitioning (`DataPartition`)

Given a parent `NodeRange` (`active[start..end]`), a `PartitionColumn`, and a `SplitDecision` (numerical `bin <= threshold`, categorical `left_bitset`, plus explicit `missing_bin -> default_left`), `DataPartition::split` partitions sample indices into contiguous `[left_range, right_range]`:

### 4.1 Universal 256-Bit Split Lookup Folding
For all 8-bit layouts (`DenseU8`, `BundledDenseU8`), `SplitDecision::build_u8_lut()` pre-folds numerical thresholds, categorical bitsets, `missing_bin -> default_left`, and EFB sub-feature decoding (`BundledSubFeatureWindow::decode_bin`) into a single 256-bit `[u64; 4]` lookup table. Every bin `b in 0..=255` evaluates in constant time with zero branches on split type or missingness.

### 4.2 Two-Pass Deterministic Parallel Partitioning
1. **Pass 1 (Block Evaluation & Bitmaps):** Active rows are divided into fixed-size blocks. Each worker evaluates `go_left` for every row in its block, packs results into a 64-bit bitmap buffer (pre-allocated in `DataPartition`), and records `block_left_count`. Any out-of-bounds index or invalid bin is reported atomically via lock-free `PartitionEvalError::pack_u64` (zero allocations).
2. **Exclusive Prefix Sum:** Over `block_left_count` (and complementary `block_right_count = block_len - block_left_count`), computing exact disjoint destination offsets `[left_off, right_off]` for every block.
3. **Pass 2 (Branchless Bitmap Compression):** Each worker scatters its block's `u32` row indices directly into `scratch[left_off..]` and `scratch[right_off..]`, preserving relative row order identically across `1T` and `NT`.

### 4.3 `x86_64` AVX2 8-Wide LUT-Compress Kernel (`partition/simd_x86.rs`)
- **Evaluation:** Loads 8 `u32` sample indices, gathers 8 bin bytes, performs an in-register hoisted `vpshufb` nibble/byte LUT lookup (`U8BitsetLutAvx2`), and emits an 8-bit direction bitmask via `_mm256_movemask_epi8` / `_mm_movemask_epi8`.
- **Compression:** For each 8-bit mask `m in 0..=255`, a 256-entry compile-time `vpermps` / `vpermd` shuffle-index table (`COMPRESS_LUT_8`) packs all `popcnt(m)` left-going `u32` indices contiguously into one 256-bit unaligned store (`_mm256_storeu_si256`), and uses the inverted mask `(!m) & 0xFF` to pack right-going indices in parallel — achieving zero branch mispredictions and `0`-ULP bit identity with `partition/scalar.rs`.
- **Small-leaf & sparse fast paths:** Small leaves execute in-place single-threaded to avoid barrier overhead; sparse columns (`SparseU8`, `SparseU16`, `BundledSparse*`) use merge-join / binary-search scans against strictly ascending `row_indices`.
