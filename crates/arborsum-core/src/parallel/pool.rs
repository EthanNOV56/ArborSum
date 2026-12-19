//! Scoped spin-then-park barrier [`ThreadPool`] with zero-allocation dispatch.

#![deny(unsafe_code)]

use core::any::Any;
use core::cell::{Cell, RefCell, UnsafeCell};
use core::fmt;
use core::ops::Range;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Condvar, Mutex, TryLockError};
use std::thread::{self, JoinHandle};

use crate::config::ParallelismConfig;
use crate::error::{ArborError, Result};
use crate::parallel::padded::{CacheLineAligned, CachePadded};
use crate::parallel::topology::CpuTopology;

/// Maximum supported worker-pool thread count.
pub const MAX_POOL_THREADS: usize = 4096;

/// Default busy-wait spin iterations before parking on OS condition variable.
///
/// Tuned (`2048` `PAUSE` hints ≈ 6–10 µs on modern x86_64) to stay spin-hot across
/// multi-core barrier hops and small/medium tree leaves without risking infinite-spin
/// preemption livelock.
#[cfg(not(miri))]
pub const DEFAULT_SPIN_ITERS: u32 = 2048;

/// Reduced busy-wait spin iterations under Miri so interpreter execution exercises both
/// spinning and parking without excessive interpreter overhead.
#[cfg(miri)]
pub const DEFAULT_SPIN_ITERS: u32 = 4;

/// Sentinel epoch published in [`Drop`] to instruct all worker threads to exit cleanly.
const SHUTDOWN_EPOCH: u64 = u64::MAX;

/// Monotonic generator assigning every [`ThreadPool`] instance a unique non-zero identity.
static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

/// Zero-heap thread-local stack of active pool IDs (spills to `overflow` only beyond depth 8).
struct ActivePoolStack {
    inline: Cell<([u64; 8], usize)>,
    overflow: RefCell<Vec<u64>>,
}

/// Snapshot of a dispatcher thread's active ancestor pools propagated to workers during nested
/// cross-pool dispatch (`Pool A -> Pool B -> Pool A`) to prevent cross-pool deadlocks.
struct AncestorPools {
    inline: [u64; 8],
    inline_len: usize,
    overflow: Vec<u64>,
}

impl ActivePoolStack {
    const fn new() -> Self {
        Self {
            inline: Cell::new(([0; 8], 0)),
            overflow: RefCell::new(Vec::new()),
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.inline.get().1 == 0
    }

    fn snapshot(&self) -> AncestorPools {
        let (inline, inline_len) = self.inline.get();
        let overflow = if inline_len == inline.len() {
            self.overflow.borrow().clone()
        } else {
            Vec::new()
        };
        AncestorPools {
            inline,
            inline_len,
            overflow,
        }
    }

    #[inline]
    fn contains(&self, pool_id: u64) -> bool {
        let (buf, len) = self.inline.get();
        if buf[..len].contains(&pool_id) {
            return true;
        }
        if len == buf.len() {
            return self.overflow.borrow().contains(&pool_id);
        }
        false
    }

    #[inline]
    fn push(&self, pool_id: u64) {
        let (mut buf, len) = self.inline.get();
        if len < buf.len() {
            buf[len] = pool_id;
            self.inline.set((buf, len + 1));
        } else {
            self.overflow.borrow_mut().push(pool_id);
        }
    }

    #[inline]
    fn pop(&self, expected_pool_id: u64) {
        let (mut buf, len) = self.inline.get();
        if len == buf.len() {
            let mut overflow = self.overflow.borrow_mut();
            if !overflow.is_empty() {
                let popped = overflow.pop();
                debug_assert_eq!(popped, Some(expected_pool_id));
                return;
            }
        }
        debug_assert!(len > 0);
        if len > 0 {
            let new_len = len - 1;
            debug_assert_eq!(buf[new_len], expected_pool_id);
            buf[new_len] = 0;
            self.inline.set((buf, new_len));
        }
    }
}

thread_local! {
    static TLS_ACTIVE_POOLS: ActivePoolStack = const { ActivePoolStack::new() };
}

#[inline]
fn is_pool_active(pool_id: u64) -> bool {
    TLS_ACTIVE_POOLS
        .try_with(|stack| stack.contains(pool_id))
        .unwrap_or(false)
}

#[inline]
fn is_any_pool_active() -> bool {
    TLS_ACTIVE_POOLS
        .try_with(|stack| !stack.is_empty())
        .unwrap_or(false)
}

fn snapshot_active_pools() -> AncestorPools {
    TLS_ACTIVE_POOLS
        .try_with(ActivePoolStack::snapshot)
        .unwrap_or_else(|_| AncestorPools {
            inline: [0; 8],
            inline_len: 0,
            overflow: Vec::new(),
        })
}

/// RAII guard registering `pool_id` on the current thread's active-pool stack.
struct TlsPoolGuard {
    pool_id: u64,
}

impl TlsPoolGuard {
    #[inline]
    fn push(pool_id: u64) -> Self {
        let _ = TLS_ACTIVE_POOLS.try_with(|stack| stack.push(pool_id));
        Self { pool_id }
    }
}

impl Drop for TlsPoolGuard {
    #[inline]
    fn drop(&mut self) {
        let _ = TLS_ACTIVE_POOLS.try_with(|stack| stack.pop(self.pool_id));
    }
}

/// RAII guard registering a dispatcher's ancestor pools on a worker thread for one epoch.
struct TlsAncestorsGuard<'a> {
    ancestors: &'a AncestorPools,
}

impl<'a> TlsAncestorsGuard<'a> {
    fn push(ancestors: &'a AncestorPools) -> Self {
        let _ = TLS_ACTIVE_POOLS.try_with(|stack| {
            for &id in &ancestors.inline[..ancestors.inline_len] {
                stack.push(id);
            }
            for &id in &ancestors.overflow {
                stack.push(id);
            }
        });
        Self { ancestors }
    }
}

impl Drop for TlsAncestorsGuard<'_> {
    fn drop(&mut self) {
        let _ = TLS_ACTIVE_POOLS.try_with(|stack| {
            for &id in self.ancestors.overflow.iter().rev() {
                stack.pop(id);
            }
            for &id in self.ancestors.inline[..self.ancestors.inline_len]
                .iter()
                .rev()
            {
                stack.pop(id);
            }
        });
    }
}

/// Trait implemented by stack-allocated epoch tasks dispatched to workers without heap allocation.
trait WorkerTask: Sync {
    fn exec(&self, tid: usize);
}

/// Wrapper forwarding a [`WorkerTask`] alongside optional inherited dispatcher ancestor pools.
struct EpochTask<'a, T: WorkerTask> {
    task: &'a T,
    ancestors: Option<&'a AncestorPools>,
}

impl<T: WorkerTask> WorkerTask for EpochTask<'_, T> {
    #[inline]
    fn exec(&self, tid: usize) {
        if let Some(ancestors) = self.ancestors {
            let _ancestors_guard = TlsAncestorsGuard::push(ancestors);
            self.task.exec(tid);
        } else {
            self.task.exec(tid);
        }
    }
}

struct StaticTask<'a, F> {
    len: usize,
    active_threads: usize,
    f: &'a F,
}

impl<F: Fn(Range<usize>) + Sync> WorkerTask for StaticTask<'_, F> {
    #[inline]
    fn exec(&self, tid: usize) {
        if tid >= self.active_threads {
            return;
        }
        let base = self.len / self.active_threads;
        let rem = self.len % self.active_threads;
        let start = tid * base + tid.min(rem);
        let end = start + base + usize::from(tid < rem);
        (self.f)(start..end);
    }
}

struct DynamicTask<'a, F> {
    len: usize,
    step: usize,
    use_fast_fetch_add: bool,
    next_idx: CachePadded<AtomicUsize>,
    f: &'a F,
}

impl<F: Fn(usize, Range<usize>) + Sync> WorkerTask for DynamicTask<'_, F> {
    #[inline]
    fn exec(&self, tid: usize) {
        if self.use_fast_fetch_add {
            loop {
                let start = self.next_idx.fetch_add(self.step, Ordering::Relaxed);
                if start >= self.len {
                    break;
                }
                let end = start + self.step.min(self.len - start);
                (self.f)(tid, start..end);
            }
        } else {
            loop {
                let mut cur = self.next_idx.load(Ordering::Relaxed);
                loop {
                    if cur >= self.len {
                        return;
                    }
                    let end = cur.saturating_add(self.step).min(self.len);
                    match self.next_idx.compare_exchange_weak(
                        cur,
                        end,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => {
                            (self.f)(tid, cur..end);
                            break;
                        }
                        Err(observed) => cur = observed,
                    }
                }
            }
        }
    }
}

struct BroadcastTask<'a, F> {
    num_threads: usize,
    f: &'a F,
}

impl<F: Fn(usize, usize) + Sync> WorkerTask for BroadcastTask<'_, F> {
    #[inline]
    fn exec(&self, tid: usize) {
        (self.f)(tid, self.num_threads);
    }
}

/// Thin 16-byte provenance-preserving job descriptor (zero fat-pointer transmutation).
#[derive(Clone, Copy)]
struct RawJob {
    ctx: *const (),
    run_worker: unsafe fn(*const (), usize),
}

#[allow(unsafe_code)]
unsafe fn idle_worker(_ctx: *const (), _tid: usize) {}

#[allow(unsafe_code)]
unsafe fn run_task_worker<T: WorkerTask>(ctx: *const (), tid: usize) {
    let task_ptr = ctx.cast::<T>();
    // SAFETY: `ctx` was created via `core::ptr::from_ref` from a live `&T` (`T: Sync`) on the
    // dispatcher's stack before publishing the current epoch with `SeqCst`, and the dispatcher's
    // `EpochGuard` blocks stack-frame exit (even on unwind) until all workers signal `done_count`.
    let task = unsafe { &*task_ptr };
    task.exec(tid);
}

impl RawJob {
    #[inline]
    const fn idle() -> Self {
        Self {
            ctx: core::ptr::null(),
            run_worker: idle_worker,
        }
    }

    #[inline]
    fn from_task<T: WorkerTask>(task: &T) -> Self {
        Self {
            ctx: core::ptr::from_ref(task).cast::<()>(),
            run_worker: run_task_worker::<T>,
        }
    }
}

/// Synchronization and job-publication state shared between dispatcher and background workers.
struct SharedState {
    spin_iters: u32,
    num_workers: usize,
    /// Monotonic generation counter: `0` initially, `+1` per epoch, `SHUTDOWN_EPOCH` on drop.
    epoch: CachePadded<AtomicU64>,
    /// Number of workers currently parked inside `wake_cv.wait`.
    parked_workers: CachePadded<AtomicUsize>,
    /// Number of workers that have finished the current epoch (`0..=num_workers`).
    done_count: CachePadded<AtomicUsize>,
    /// Flag indicating the dispatcher thread is parked inside `done_cv.wait`.
    caller_parked: CachePadded<AtomicBool>,
    /// Active job descriptor written by dispatcher between epochs and read by workers during epoch.
    job: CacheLineAligned<UnsafeCell<RawJob>>,
    /// Cold-path wakeup mutex and condvar (untouched while workers spin).
    wake_mu: Mutex<()>,
    wake_cv: Condvar,
    /// Cold-path completion mutex and condvar (untouched while workers finish within spin budget).
    done_mu: Mutex<()>,
    done_cv: Condvar,
    /// Fast flag indicating at least one worker recorded a panic in `panic_slot` for this epoch.
    has_panic: AtomicBool,
    /// Cold-path first-panic capture slot (untouched unless a worker closure panics).
    panic_slot: Mutex<Option<Box<dyn Any + Send + 'static>>>,
}

// SAFETY: Every field of `SharedState` other than `job` is `Send`. `job` holds a `RawJob`
// whose `ctx` points to a `Sync` stack task strictly for the duration of a synchronized epoch
// and is reset to `RawJob::idle()` before the epoch returns.
#[allow(unsafe_code)]
unsafe impl Send for SharedState {}

// SAFETY: Concurrent access to `job` is strictly governed by the epoch barrier protocol:
// the dispatcher (serialized by `PoolRuntime::dispatch_lock`) writes `job` only before
// publishing `epoch` with `SeqCst` and resets it only after observing `done_count == num_workers`
// with `Acquire`/`SeqCst`. Workers only read `job` after synchronizing-with `epoch` and before
// incrementing `done_count` with `SeqCst`.
#[allow(unsafe_code)]
unsafe impl Sync for SharedState {}

impl SharedState {
    fn new(num_workers: usize, spin_iters: u32) -> Self {
        Self {
            spin_iters,
            num_workers,
            epoch: CachePadded::new(AtomicU64::new(0)),
            parked_workers: CachePadded::new(AtomicUsize::new(0)),
            done_count: CachePadded::new(AtomicUsize::new(0)),
            caller_parked: CachePadded::new(AtomicBool::new(false)),
            job: CacheLineAligned::new(UnsafeCell::new(RawJob::idle())),
            wake_mu: Mutex::new(()),
            wake_cv: Condvar::new(),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
            has_panic: AtomicBool::new(false),
            panic_slot: Mutex::new(None),
        }
    }
}

/// RAII barrier guard ensuring all workers finish reading the caller's stack task before
/// the dispatcher's stack frame can return or unwind.
struct EpochGuard<'a> {
    shared: &'a SharedState,
}

impl<'a> EpochGuard<'a> {
    #[inline]
    fn arm(shared: &'a SharedState, next_epoch: u64) -> Self {
        let guard = Self { shared };
        shared.epoch.store(next_epoch, Ordering::SeqCst);
        if shared.parked_workers.load(Ordering::SeqCst) != 0 {
            let _wake_guard = shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
            shared.wake_cv.notify_all();
        }
        guard
    }
}

impl Drop for EpochGuard<'_> {
    fn drop(&mut self) {
        let num_workers = self.shared.num_workers;
        let mut done = self.shared.done_count.load(Ordering::Acquire);
        if done < num_workers {
            for _ in 0..self.shared.spin_iters {
                core::hint::spin_loop();
                done = self.shared.done_count.load(Ordering::Acquire);
                if done >= num_workers {
                    break;
                }
            }
        }
        if done < num_workers {
            let mut guard = self
                .shared
                .done_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.shared.caller_parked.store(true, Ordering::SeqCst);
            while self.shared.done_count.load(Ordering::SeqCst) < num_workers {
                guard = self
                    .shared
                    .done_cv
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
            self.shared.caller_parked.store(false, Ordering::Relaxed);
            drop(guard);
        }

        let job_ptr = self.shared.job.value.get();
        #[allow(unsafe_code)]
        {
            // SAFETY: `done_count == num_workers` has been observed with `Acquire`/`SeqCst`,
            // synchronizing-with every worker's `done_count.fetch_add(1, SeqCst)` via the
            // release sequence, and the dispatcher holds `dispatch_lock`. No worker can read
            // `job` until the next epoch is published.
            unsafe {
                job_ptr.write(RawJob::idle());
            }
        }
    }
}

fn worker_main(shared: Arc<SharedState>, pool_id: u64, worker_tid: usize) {
    let _tls_guard = TlsPoolGuard::push(pool_id);
    let mut last_epoch: u64 = 0;

    loop {
        let mut observed = shared.epoch.load(Ordering::Acquire);
        if observed == last_epoch {
            for _ in 0..shared.spin_iters {
                core::hint::spin_loop();
                observed = shared.epoch.load(Ordering::Acquire);
                if observed != last_epoch {
                    break;
                }
            }
        }

        if observed == last_epoch {
            let mut guard = shared.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
            shared.parked_workers.fetch_add(1, Ordering::SeqCst);
            observed = shared.epoch.load(Ordering::SeqCst);
            while observed == last_epoch {
                guard = shared
                    .wake_cv
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
                observed = shared.epoch.load(Ordering::Acquire);
            }
            shared.parked_workers.fetch_sub(1, Ordering::Relaxed);
            drop(guard);
        }

        if observed == SHUTDOWN_EPOCH {
            return;
        }

        let job_ptr = shared.job.value.get();
        #[allow(unsafe_code)]
        let job = {
            // SAFETY: Observing `observed != last_epoch` with `Acquire`/`SeqCst`
            // synchronizes-with the dispatcher's `epoch.store(next_epoch, SeqCst)` after it
            // wrote `shared.job`, and `done_count` has not yet been incremented for this epoch.
            unsafe { job_ptr.read() }
        };

        let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let run = job.run_worker;
            let ctx = job.ctx;
            #[allow(unsafe_code)]
            {
                // SAFETY: `job` was read within the synchronized epoch prior to signaling
                // `done_count`; `ctx` points to a live `Sync` task on the dispatcher's stack
                // kept alive by `EpochGuard`, and `worker_tid` uniquely identifies this worker.
                unsafe { run(ctx, worker_tid) };
            }
        }));

        if let Err(payload) = res {
            let mut slot = shared.panic_slot.lock().unwrap_or_else(|e| e.into_inner());
            let leftover = if slot.is_none() {
                *slot = Some(payload);
                None
            } else {
                Some(payload)
            };
            drop(slot);
            shared.has_panic.store(true, Ordering::Relaxed);
            if let Some(extra) = leftover {
                let _ = std::panic::catch_unwind(AssertUnwindSafe(move || drop(extra)));
            }
        }

        last_epoch = observed;

        let prev = shared.done_count.fetch_add(1, Ordering::SeqCst);
        if prev + 1 == shared.num_workers && shared.caller_parked.load(Ordering::SeqCst) {
            let _done_guard = shared.done_mu.lock().unwrap_or_else(|e| e.into_inner());
            shared.done_cv.notify_one();
        }
    }
}

struct PoolRuntime {
    shared: Arc<SharedState>,
    dispatch_lock: Mutex<()>,
    workers: Vec<JoinHandle<()>>,
}

/// Scoped, zero-allocation spin-then-park barrier thread pool.
///
/// The calling thread participates as thread `0`, while `num_threads - 1` persistent background
/// workers execute threads `1..num_threads`. When `num_threads == 1`, zero background threads are
/// spawned and all operations execute inline without synchronization.
pub struct ThreadPool {
    pool_id: u64,
    num_threads: usize,
    spin_iters: u32,
    runtime: Option<PoolRuntime>,
}

impl fmt::Debug for ThreadPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadPool")
            .field("pool_id", &self.pool_id)
            .field("num_threads", &self.num_threads)
            .field("spin_iters", &self.spin_iters)
            .finish()
    }
}

impl ThreadPool {
    /// Creates a scoped barrier thread pool with `num_threads` total execution threads
    /// (`num_threads - 1` persistent background workers plus caller thread `0`).
    ///
    /// When `num_threads == 1`, spawns zero background OS threads.
    /// Rejects `num_threads == 0` or `num_threads > MAX_POOL_THREADS` with
    /// [`ArborError::InvalidConfig`].
    pub fn new(num_threads: usize) -> Result<Self> {
        Self::with_spin_iters(num_threads, DEFAULT_SPIN_ITERS)
    }

    /// Creates a thread pool with an explicit spin-iteration budget before OS condition-variable
    /// parking.
    pub fn with_spin_iters(num_threads: usize, spin_iters: u32) -> Result<Self> {
        if num_threads == 0 {
            return Err(ArborError::InvalidConfig {
                field: "num_threads",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        if num_threads > MAX_POOL_THREADS {
            return Err(ArborError::InvalidConfig {
                field: "num_threads",
                reason: format!("must be <= {MAX_POOL_THREADS}, got {num_threads}"),
            });
        }

        let pool_id = NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed);
        if num_threads == 1 {
            return Ok(Self {
                pool_id,
                num_threads: 1,
                spin_iters,
                runtime: None,
            });
        }

        let num_workers = num_threads - 1;
        let shared = Arc::new(SharedState::new(num_workers, spin_iters));

        // Wrap early in `Self` so that if spawning worker `k` fails, `Drop for ThreadPool`
        // signals shutdown and cleanly joins workers `1..k`.
        let mut pool = Self {
            pool_id,
            num_threads,
            spin_iters,
            runtime: Some(PoolRuntime {
                shared: Arc::clone(&shared),
                dispatch_lock: Mutex::new(()),
                workers: Vec::with_capacity(num_workers),
            }),
        };

        for worker_tid in 1..num_threads {
            let worker_shared = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("arborsum-w{worker_tid}"))
                .spawn(move || worker_main(worker_shared, pool_id, worker_tid))
                .map_err(|err| ArborError::Io {
                    context: "ThreadPool::spawn",
                    message: format!("failed to spawn worker thread {worker_tid}: {err}"),
                })?;
            if let Some(runtime) = pool.runtime.as_mut() {
                runtime.workers.push(handle);
            }
        }

        Ok(pool)
    }

    /// Explicit thread counts bypass topology detection. Auto-sized pools run
    /// inline inside an ArborSum dispatch and respect a positive
    /// `RAYON_NUM_THREADS` cap when running outside one.
    pub fn from_config(config: &ParallelismConfig) -> Result<Self> {
        if let Some(n) = config.num_threads {
            return Self::new(n);
        }
        if is_any_pool_active() {
            return Self::new(1);
        }
        Self::new(CpuTopology::detect().resolve_num_threads(config)?)
    }

    /// Total execution threads (`>= 1`, including the caller thread).
    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Configured spin-loop iterations before condition-variable parking.
    #[inline]
    pub fn spin_iters(&self) -> u32 {
        self.spin_iters
    }

    /// Static balanced range fork-join over `0..len` respecting `min_grain`.
    ///
    /// - If `len == 0`, returns immediately without invoking `f`.
    /// - If `self.num_threads() == 1`, `len <= min_grain.max(1)`, or called re-entrantly from
    ///   within this pool, executes `f(0..len)` inline on the calling thread with zero barrier
    ///   overhead.
    /// - Never invokes `f` with an empty `Range`. Ranges partition `0..len` contiguously with
    ///   at most 1 element difference between active threads.
    pub fn for_each_range<F>(&self, len: usize, min_grain: usize, f: F)
    where
        F: Fn(Range<usize>) + Sync,
    {
        if len == 0 {
            return;
        }
        let grain = min_grain.max(1);
        let max_parts = len.div_ceil(grain);
        let active_threads = self.num_threads.min(max_parts);
        if active_threads <= 1 || is_pool_active(self.pool_id) {
            f(0..len);
            return;
        }

        let task = StaticTask {
            len,
            active_threads,
            f: &f,
        };
        if !self.try_dispatch_task(&task) {
            let _inline_guard = TlsPoolGuard::push(self.pool_id);
            f(0..len);
        }
    }

    /// Dynamic work-claiming fork-join over `0..len` in chunks of `chunk_size.max(1)`.
    ///
    /// Passes `(thread_id, chunk_range)` where `0 <= thread_id < self.num_threads()`.
    /// Fast cores claim consecutive chunks via an atomic cursor without stalling behind slower
    /// cores.
    /// - If `len == 0`, returns immediately without invoking `f`.
    /// - If `self.num_threads() == 1`, `len <= chunk_size.max(1)`, or called re-entrantly from
    ///   within this pool, executes `f(0, 0..len)` inline on the calling thread with zero barrier
    ///   overhead.
    pub fn for_each_dynamic<F>(&self, len: usize, chunk_size: usize, f: F)
    where
        F: Fn(usize, Range<usize>) + Sync,
    {
        if len == 0 {
            return;
        }
        let step = chunk_size.max(1).min(len);
        if self.num_threads == 1 || len <= step || is_pool_active(self.pool_id) {
            f(0, 0..len);
            return;
        }

        let task = DynamicTask {
            len,
            step,
            use_fast_fetch_add: len <= usize::MAX / (self.num_threads + 2),
            next_idx: CachePadded::new(AtomicUsize::new(0)),
            f: &f,
        };
        if !self.try_dispatch_task(&task) {
            let _inline_guard = TlsPoolGuard::push(self.pool_id);
            f(0, 0..len);
        }
    }

    /// Executes `f(thread_id, num_threads)` exactly once for each `thread_id` in
    /// `0..self.num_threads()`.
    ///
    /// - If `self.num_threads() == 1`, executes `f(0, 1)` inline with zero synchronization.
    /// - If called re-entrantly from within this pool, executes
    ///   `for tid in 0..num_threads { f(tid, num_threads); }` sequentially on the calling thread
    ///   to uphold the execution contract without deadlocking.
    pub fn broadcast<F>(&self, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if self.num_threads == 1 {
            f(0, 1);
            return;
        }
        if is_pool_active(self.pool_id) {
            for tid in 0..self.num_threads {
                f(tid, self.num_threads);
            }
            return;
        }

        let task = BroadcastTask {
            num_threads: self.num_threads,
            f: &f,
        };
        if !self.try_dispatch_task(&task) {
            let _inline_guard = TlsPoolGuard::push(self.pool_id);
            for tid in 0..self.num_threads {
                f(tid, self.num_threads);
            }
        }
    }

    /// Dispatches a stack-allocated task across all worker threads and thread `0`.
    ///
    /// Returns `false` only when called from within another active pool while this pool's
    /// `dispatch_lock` is already held elsewhere, instructing the caller to fall back to inline
    /// execution to avoid cross-pool AB-BA deadlocks.
    fn try_dispatch_task<T: WorkerTask>(&self, task: &T) -> bool {
        let Some(runtime) = self.runtime.as_ref() else {
            task.exec(0);
            return true;
        };

        let nested = is_any_pool_active();
        let dispatch_guard = if nested {
            match runtime.dispatch_lock.try_lock() {
                Ok(guard) => guard,
                Err(TryLockError::Poisoned(err)) => err.into_inner(),
                Err(TryLockError::WouldBlock) => return false,
            }
        } else {
            runtime
                .dispatch_lock
                .lock()
                .unwrap_or_else(|e| e.into_inner())
        };

        let ancestors = if nested {
            Some(snapshot_active_pools())
        } else {
            None
        };
        let tls_guard = TlsPoolGuard::push(self.pool_id);

        let shared = &runtime.shared;
        let prev_epoch = shared.epoch.load(Ordering::Relaxed);
        let next_epoch = prev_epoch.wrapping_add(1);
        assert!(
            next_epoch < SHUTDOWN_EPOCH,
            "ThreadPool epoch counter exhausted"
        );

        shared.done_count.store(0, Ordering::Relaxed);
        let epoch_task = EpochTask {
            task,
            ancestors: ancestors.as_ref(),
        };
        let raw_job = RawJob::from_task(&epoch_task);
        let job_ptr = shared.job.value.get();
        #[allow(unsafe_code)]
        {
            // SAFETY: Caller holds `dispatch_lock` and no worker is active in an epoch
            // (all prior workers synchronized via `done_count` before the previous epoch ended).
            unsafe {
                job_ptr.write(raw_job);
            }
        }

        let epoch_guard = EpochGuard::arm(shared, next_epoch);

        let caller_res = std::panic::catch_unwind(AssertUnwindSafe(|| {
            task.exec(0);
        }));

        // Wait unconditionally for all workers to complete and clear `shared.job` before
        // draining panics or returning/unwinding from this stack frame.
        drop(epoch_guard);

        let worker_panic = if shared.has_panic.load(Ordering::Relaxed) {
            shared.has_panic.store(false, Ordering::Relaxed);
            shared
                .panic_slot
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .take()
        } else {
            None
        };

        drop(tls_guard);
        drop(dispatch_guard);

        if let Err(caller_payload) = caller_res {
            drop(worker_panic);
            std::panic::resume_unwind(caller_payload);
        }
        if let Some(worker_payload) = worker_panic {
            std::panic::resume_unwind(worker_payload);
        }

        true
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        if let Some(mut runtime) = self.runtime.take() {
            runtime.shared.epoch.store(SHUTDOWN_EPOCH, Ordering::SeqCst);
            {
                let _wake_guard = runtime
                    .shared
                    .wake_mu
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                runtime.shared.wake_cv.notify_all();
            }
            for handle in runtime.workers.drain(..) {
                let _ = handle.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use core::sync::atomic::AtomicUsize;

    use super::*;
    use crate::config::ParallelMode;

    #[test]
    fn pool_rejects_zero_and_excessive_threads() {
        assert!(matches!(
            ThreadPool::new(0),
            Err(ArborError::InvalidConfig {
                field: "num_threads",
                ..
            })
        ));
        assert!(matches!(
            ThreadPool::new(MAX_POOL_THREADS + 1),
            Err(ArborError::InvalidConfig {
                field: "num_threads",
                ..
            })
        ));
        assert!(matches!(
            ThreadPool::with_spin_iters(0, 16),
            Err(ArborError::InvalidConfig {
                field: "num_threads",
                ..
            })
        ));
        assert!(matches!(
            ThreadPool::with_spin_iters(MAX_POOL_THREADS + 1, 16),
            Err(ArborError::InvalidConfig {
                field: "num_threads",
                ..
            })
        ));
    }

    #[test]
    fn pool_single_thread_zero_worker_fast_path() {
        let pool = ThreadPool::new(1).expect("1-thread pool must succeed");
        assert_eq!(pool.num_threads(), 1);
        assert_eq!(pool.spin_iters(), DEFAULT_SPIN_ITERS);
        assert!(pool.runtime.is_none());
        assert!(format!("{pool:?}").contains("ThreadPool"));

        let caller_tid = thread::current().id();

        let range_sum = AtomicUsize::new(0);
        pool.for_each_range(32, 4, |range| {
            assert_eq!(thread::current().id(), caller_tid);
            assert_eq!(range, 0..32);
            range_sum.fetch_add(range.sum::<usize>(), Ordering::Relaxed);
        });
        assert_eq!(range_sum.load(Ordering::Relaxed), (0..32).sum::<usize>());

        let dyn_sum = AtomicUsize::new(0);
        pool.for_each_dynamic(25, 4, |tid, range| {
            assert_eq!(thread::current().id(), caller_tid);
            assert_eq!(tid, 0);
            assert_eq!(range, 0..25);
            dyn_sum.fetch_add(range.sum::<usize>(), Ordering::Relaxed);
        });
        assert_eq!(dyn_sum.load(Ordering::Relaxed), (0..25).sum::<usize>());

        let bcast_calls = AtomicUsize::new(0);
        pool.broadcast(|tid, n| {
            assert_eq!(thread::current().id(), caller_tid);
            assert_eq!(tid, 0);
            assert_eq!(n, 1);
            bcast_calls.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(bcast_calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn pool_for_each_range_zero_len_and_sub_grain_inline_bypass() {
        let pool = ThreadPool::new(4).expect("4-thread pool must succeed");
        let caller_id = thread::current().id();

        let calls = AtomicUsize::new(0);
        pool.for_each_range(0, 1, |_| {
            calls.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        pool.for_each_range(16, 16, |range| {
            assert_eq!(thread::current().id(), caller_id);
            assert_eq!(range, 0..16);
            calls.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(calls.load(Ordering::Relaxed), 1);

        pool.for_each_range(10, 32, |range| {
            assert_eq!(thread::current().id(), caller_id);
            assert_eq!(range, 0..10);
            calls.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(calls.load(Ordering::Relaxed), 2);

        // Verify zero worker epochs were dispatched during inline bypasses.
        let runtime = pool.runtime.as_ref().expect("4T pool has runtime");
        assert_eq!(runtime.shared.epoch.load(Ordering::Acquire), 0);
    }

    #[test]
    fn pool_for_each_range_exact_partition_cover_and_no_empty_ranges() {
        let pool = ThreadPool::new(4).expect("4-thread pool must succeed");
        for &len in &[1usize, 2, 3, 7, 15, 16, 17, 63, 64, 65, 127] {
            for &min_grain in &[0usize, 1, 4, 16] {
                let hits: Vec<AtomicUsize> = (0..len).map(|_| AtomicUsize::new(0)).collect();
                let range_count = AtomicUsize::new(0);
                pool.for_each_range(len, min_grain, |range| {
                    assert!(
                        !range.is_empty(),
                        "empty range for len={len}, grain={min_grain}"
                    );
                    range_count.fetch_add(1, Ordering::Relaxed);
                    for i in range {
                        hits[i].fetch_add(1, Ordering::Relaxed);
                    }
                });
                let expected_parts = pool.num_threads().min(len.div_ceil(min_grain.max(1)));
                assert_eq!(range_count.load(Ordering::Relaxed), expected_parts);
                for (idx, hit) in hits.iter().enumerate() {
                    assert_eq!(
                        hit.load(Ordering::Relaxed),
                        1,
                        "index {idx} visited wrong count for len={len}, grain={min_grain}"
                    );
                }
            }
        }
    }

    #[test]
    fn pool_for_each_dynamic_exact_cover_and_valid_tids() {
        let pool = ThreadPool::new(4).expect("4-thread pool must succeed");
        for &len in &[0usize, 1, 5, 37, 128] {
            for &chunk_size in &[0usize, 1, 3, 16, 256] {
                let hits: Vec<AtomicUsize> = (0..len).map(|_| AtomicUsize::new(0)).collect();
                let calls = AtomicUsize::new(0);
                pool.for_each_dynamic(len, chunk_size, |tid, range| {
                    assert!(tid < 4, "invalid tid {tid}");
                    assert!(!range.is_empty(), "empty dynamic range");
                    calls.fetch_add(1, Ordering::Relaxed);
                    for i in range {
                        hits[i].fetch_add(1, Ordering::Relaxed);
                    }
                });
                if len == 0 {
                    assert_eq!(calls.load(Ordering::Relaxed), 0);
                } else {
                    for (idx, hit) in hits.iter().enumerate() {
                        assert_eq!(
                            hit.load(Ordering::Relaxed),
                            1,
                            "index {idx} mismatch for len={len}, chunk={chunk_size}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn pool_for_each_dynamic_load_balances_under_simulated_straggler() {
        let pool = ThreadPool::new(4).expect("4-thread pool must succeed");
        let len = 64usize;
        let hits: Vec<AtomicUsize> = (0..len).map(|_| AtomicUsize::new(0)).collect();
        let per_tid_chunks: [CachePadded<AtomicUsize>; 4] =
            core::array::from_fn(|_| CachePadded::new(AtomicUsize::new(0)));

        pool.for_each_dynamic(len, 1, |tid, range| {
            assert!(tid < 4);
            assert_eq!(range.len(), 1);
            if tid == 3 {
                for _ in 0..8 {
                    thread::yield_now();
                }
            }
            per_tid_chunks[tid].fetch_add(1, Ordering::Relaxed);
            for i in range {
                hits[i].fetch_add(1, Ordering::Relaxed);
            }
        });

        let total_claimed: usize = per_tid_chunks
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .sum();
        assert_eq!(total_claimed, len);
        for hit in &hits {
            assert_eq!(hit.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn pool_broadcast_visits_every_thread_id_once() {
        let pool = ThreadPool::new(4).expect("4-thread pool must succeed");
        let mask = AtomicUsize::new(0);
        let counts: [CachePadded<AtomicUsize>; 4] =
            core::array::from_fn(|_| CachePadded::new(AtomicUsize::new(0)));

        pool.broadcast(|tid, num_threads| {
            assert_eq!(num_threads, 4);
            assert!(tid < 4);
            mask.fetch_or(1usize << tid, Ordering::Relaxed);
            counts[tid].fetch_add(1, Ordering::Relaxed);
        });

        assert_eq!(mask.load(Ordering::Relaxed), (1usize << 4) - 1);
        for count in &counts {
            assert_eq!(count.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn pool_spin_zero_forces_condvar_park_and_wake_across_epochs() {
        let pool = ThreadPool::with_spin_iters(3, 0).expect("3T spin=0 pool must succeed");
        assert_eq!(pool.spin_iters(), 0);

        for epoch in 0..20usize {
            // Brief yield before publishing lets workers settle into `wake_cv.wait`.
            thread::yield_now();

            match epoch % 3 {
                0 => {
                    let sum = AtomicUsize::new(0);
                    pool.for_each_range(36, 1, |range| {
                        thread::yield_now();
                        sum.fetch_add(range.sum::<usize>(), Ordering::Relaxed);
                    });
                    assert_eq!(sum.load(Ordering::Relaxed), (0..36).sum::<usize>());
                }
                1 => {
                    let sum = AtomicUsize::new(0);
                    pool.for_each_dynamic(36, 3, |_tid, range| {
                        thread::yield_now();
                        sum.fetch_add(range.sum::<usize>(), Ordering::Relaxed);
                    });
                    assert_eq!(sum.load(Ordering::Relaxed), (0..36).sum::<usize>());
                }
                _ => {
                    let mask = AtomicUsize::new(0);
                    pool.broadcast(|tid, n| {
                        assert_eq!(n, 3);
                        if tid > 0 {
                            thread::yield_now();
                        }
                        mask.fetch_or(1usize << tid, Ordering::Relaxed);
                    });
                    assert_eq!(mask.load(Ordering::Relaxed), 0b111);
                }
            }
        }
    }

    #[test]
    fn pool_reentrant_nested_call_from_worker_and_caller_does_not_deadlock() {
        let pool_a = ThreadPool::new(3).expect("pool_a must succeed");
        let pool_b = ThreadPool::new(2).expect("pool_b must succeed");

        // Same-pool re-entrancy from both caller (`tid == 0`) and workers (`tid > 0`).
        let range_totals = AtomicUsize::new(0);
        let dyn_totals = AtomicUsize::new(0);
        let bcast_totals = AtomicUsize::new(0);

        pool_a.broadcast(|_outer_tid, outer_n| {
            assert_eq!(outer_n, 3);

            pool_a.for_each_range(16, 2, |range| {
                range_totals.fetch_add(range.sum::<usize>(), Ordering::Relaxed);
            });

            pool_a.for_each_dynamic(12, 3, |inner_tid, range| {
                assert_eq!(inner_tid, 0);
                dyn_totals.fetch_add(range.sum::<usize>(), Ordering::Relaxed);
            });

            let inner_mask = AtomicUsize::new(0);
            pool_a.broadcast(|inner_tid, inner_n| {
                assert_eq!(inner_n, 3);
                inner_mask.fetch_or(1usize << inner_tid, Ordering::Relaxed);
            });
            assert_eq!(inner_mask.load(Ordering::Relaxed), 0b111);
            bcast_totals.fetch_add(1, Ordering::Relaxed);
        });

        assert_eq!(
            range_totals.load(Ordering::Relaxed),
            3 * (0..16).sum::<usize>()
        );
        assert_eq!(
            dyn_totals.load(Ordering::Relaxed),
            3 * (0..12).sum::<usize>()
        );
        assert_eq!(bcast_totals.load(Ordering::Relaxed), 3);

        // Cross-pool nesting: Pool A -> Pool B -> Pool A (verifies ancestor propagation).
        let cross_sum = AtomicUsize::new(0);
        pool_a.broadcast(|_tid_a, _| {
            pool_b.broadcast(|_tid_b, _| {
                pool_a.for_each_range(8, 1, |range| {
                    cross_sum.fetch_add(range.sum::<usize>(), Ordering::Relaxed);
                });
            });
        });
        assert_eq!(
            cross_sum.load(Ordering::Relaxed),
            3 * 2 * (0..8).sum::<usize>()
        );

        // Concurrent opposite-order cross-pool nesting (`A -> B` alongside `B -> A`).
        let ab_sum = AtomicUsize::new(0);
        let ba_sum = AtomicUsize::new(0);
        let pool_a_ref = &pool_a;
        let pool_b_ref = &pool_b;
        let ab_ref = &ab_sum;
        let ba_ref = &ba_sum;
        thread::scope(|scope| {
            scope.spawn(move || {
                for _ in 0..4 {
                    pool_a_ref.broadcast(|_, _| {
                        pool_b_ref.for_each_range(6, 1, |range| {
                            ab_ref.fetch_add(range.sum::<usize>(), Ordering::Relaxed);
                        });
                    });
                }
            });
            scope.spawn(move || {
                for _ in 0..4 {
                    pool_b_ref.broadcast(|_, _| {
                        pool_a_ref.for_each_range(6, 1, |range| {
                            ba_ref.fetch_add(range.sum::<usize>(), Ordering::Relaxed);
                        });
                    });
                }
            });
        });
        assert_eq!(
            ab_sum.load(Ordering::Relaxed),
            4 * 3 * (0..6).sum::<usize>()
        );
        assert_eq!(
            ba_sum.load(Ordering::Relaxed),
            4 * 2 * (0..6).sum::<usize>()
        );

        // Exercise `ActivePoolStack` overflow spill beyond inline depth 8.
        let stack = ActivePoolStack::new();
        for id in 1..=12u64 {
            stack.push(id);
            assert!(stack.contains(id));
        }
        assert!(!stack.contains(99));
        for id in (1..=12u64).rev() {
            assert!(stack.contains(id));
            stack.pop(id);
            assert!(!stack.contains(id));
        }
    }

    #[test]
    fn pool_concurrent_external_callers_on_shared_ref_serialize_soundly() {
        let pool = ThreadPool::new(3).expect("3T pool must succeed");
        let pool_ref = &pool;

        thread::scope(|scope| {
            let h1 = scope.spawn(move || {
                for iter in 0..15usize {
                    let sum = AtomicUsize::new(0);
                    if iter.is_multiple_of(2) {
                        pool_ref.for_each_range(30, 2, |range| {
                            sum.fetch_add(range.sum::<usize>(), Ordering::Relaxed);
                        });
                    } else {
                        pool_ref.for_each_dynamic(30, 5, |_tid, range| {
                            sum.fetch_add(range.sum::<usize>(), Ordering::Relaxed);
                        });
                    }
                    assert_eq!(sum.load(Ordering::Relaxed), (0..30).sum::<usize>());
                }
            });

            let h2 = scope.spawn(move || {
                for _ in 0..15usize {
                    let mask = AtomicUsize::new(0);
                    pool_ref.broadcast(|tid, n| {
                        assert_eq!(n, 3);
                        mask.fetch_or(1usize << tid, Ordering::Relaxed);
                    });
                    assert_eq!(mask.load(Ordering::Relaxed), 0b111);
                }
            });

            h1.join().expect("caller thread 1 must not panic");
            h2.join().expect("caller thread 2 must not panic");
        });
    }

    #[test]
    fn pool_worker_panic_synchronizes_stack_borrow_and_propagates() {
        let pool = ThreadPool::new(3).expect("3T pool must succeed");
        let observed_sum = AtomicU64::new(0);

        let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
            // Stack-local array borrowed across workers; must stay valid until all workers exit.
            let stack_data: [u64; 32] = core::array::from_fn(|i| (i as u64) + 1);
            pool.broadcast(|tid, _| {
                if tid == 2 {
                    panic!("worker-boom-2");
                }
                if tid == 1 {
                    for _ in 0..8 {
                        thread::yield_now();
                    }
                    let sum: u64 = stack_data.iter().sum();
                    observed_sum.store(sum, Ordering::Relaxed);
                }
            });
        }));

        let payload = result.expect_err("worker panic must propagate to caller");
        let msg = payload
            .downcast_ref::<&'static str>()
            .copied()
            .expect("expected static str panic payload");
        assert_eq!(msg, "worker-boom-2");
        assert_eq!(observed_sum.load(Ordering::Relaxed), (1..=32u64).sum());
    }

    #[test]
    fn pool_caller_slice_panic_waits_for_workers_and_remains_reusable() {
        let pool = ThreadPool::new(3).expect("3T pool must succeed");

        // Case A: caller (`tid == 0`) panics while workers read stack-borrowed data.
        let worker_sum = AtomicU64::new(0);
        let res_a = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let stack_data: [u64; 16] = core::array::from_fn(|i| (i as u64) + 10);
            pool.broadcast(|tid, _| {
                if tid == 0 {
                    panic!("caller-boom");
                }
                for _ in 0..6 {
                    thread::yield_now();
                }
                let sum: u64 = stack_data.iter().sum();
                worker_sum.fetch_add(sum, Ordering::Relaxed);
            });
        }));
        let msg_a = res_a
            .expect_err("caller panic must unwind")
            .downcast_ref::<&'static str>()
            .copied()
            .expect("expected static str panic payload");
        assert_eq!(msg_a, "caller-boom");
        assert_eq!(
            worker_sum.load(Ordering::Relaxed),
            2 * (10..26u64).sum::<u64>()
        );

        // Case B: both caller (`tid == 0`) and worker (`tid == 1`) panic in the same epoch.
        let res_b = std::panic::catch_unwind(AssertUnwindSafe(|| {
            pool.broadcast(|tid, _| {
                if tid == 0 {
                    panic!("caller-dual-boom");
                }
                if tid == 1 {
                    panic!("worker-dual-boom");
                }
            });
        }));
        let msg_b = res_b
            .expect_err("dual panic must unwind")
            .downcast_ref::<&'static str>()
            .copied()
            .expect("expected static str panic payload");
        assert_eq!(msg_b, "caller-dual-boom");

        // Case C: pool remains completely healthy and `panic_slot` is drained.
        let sum = AtomicUsize::new(0);
        pool.for_each_range(40, 4, |range| {
            sum.fetch_add(range.sum::<usize>(), Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Relaxed), (0..40).sum::<usize>());
    }

    #[test]
    fn pool_repeated_create_execute_drop_lifecycle_leaks_zero_threads() {
        for &n in &[1usize, 2, 4] {
            // Immediate drop without running any epoch.
            let unused = ThreadPool::new(n).expect("pool creation must succeed");
            drop(unused);

            // Create, execute work across all scheduling modes, and drop.
            let pool = ThreadPool::new(n).expect("pool creation must succeed");
            let sum = AtomicUsize::new(0);
            pool.for_each_range(32, 4, |range| {
                sum.fetch_add(range.sum::<usize>(), Ordering::Relaxed);
            });
            assert_eq!(sum.load(Ordering::Relaxed), (0..32).sum::<usize>());

            let bcast = AtomicUsize::new(0);
            pool.broadcast(|_, _| {
                bcast.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(bcast.load(Ordering::Relaxed), n);
            drop(pool);
        }
    }

    #[test]
    fn pool_dynamic_large_chunk_size_overflow_guard() {
        let pool = ThreadPool::new(4).expect("4T pool must succeed");

        let hits: Vec<AtomicUsize> = (0..10).map(|_| AtomicUsize::new(0)).collect();
        pool.for_each_dynamic(10, usize::MAX, |tid, range| {
            assert_eq!(tid, 0);
            assert_eq!(range, 0..10);
            for i in range {
                hits[i].fetch_add(1, Ordering::Relaxed);
            }
        });
        for hit in &hits {
            assert_eq!(hit.load(Ordering::Relaxed), 1);
        }

        // Also exercise the overflow-guarded `fetch_update` path directly across all workers.
        let hits_guarded: Vec<AtomicUsize> = (0..37).map(|_| AtomicUsize::new(0)).collect();
        let f = |tid: usize, range: Range<usize>| {
            assert!(tid < 4);
            assert!(!range.is_empty());
            for i in range {
                hits_guarded[i].fetch_add(1, Ordering::Relaxed);
            }
        };
        let guarded_task = DynamicTask {
            len: 37,
            step: 5,
            use_fast_fetch_add: false,
            next_idx: CachePadded::new(AtomicUsize::new(0)),
            f: &f,
        };
        assert!(pool.try_dispatch_task(&guarded_task));
        for hit in &hits_guarded {
            assert_eq!(hit.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn pool_from_config_validates_and_builds() {
        let bad_zero = ParallelismConfig {
            num_threads: Some(0),
            mode: ParallelMode::Auto,
        };
        assert!(matches!(
            ThreadPool::from_config(&bad_zero),
            Err(ArborError::InvalidConfig {
                field: "num_threads",
                ..
            })
        ));

        let bad_huge = ParallelismConfig {
            num_threads: Some(MAX_POOL_THREADS + 1),
            mode: ParallelMode::Auto,
        };
        assert!(matches!(
            ThreadPool::from_config(&bad_huge),
            Err(ArborError::InvalidConfig {
                field: "num_threads",
                ..
            })
        ));

        let two = ParallelismConfig {
            num_threads: Some(2),
            mode: ParallelMode::ForceColWise,
        };
        let pool_two = ThreadPool::from_config(&two).expect("2-thread config must succeed");
        assert_eq!(pool_two.num_threads(), 2);
        let mask = AtomicUsize::new(0);
        pool_two.broadcast(|tid, _| {
            mask.fetch_or(1usize << tid, Ordering::Relaxed);
        });
        assert_eq!(mask.load(Ordering::Relaxed), 0b11);

        let auto_pool =
            ThreadPool::from_config(&ParallelismConfig::default()).expect("default config valid");
        assert!(auto_pool.num_threads() >= 1);
    }
}
