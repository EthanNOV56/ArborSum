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

/// Default active wait iterations (tight spin + terminal cooperative yield) before parking
/// on an OS condition variable.
///
/// Uses a portable three-phase backoff:
/// 1. Tight user-space `core::hint::spin_loop()` (`min(spin_iters - 1, TIGHT_SPIN_CAP)`,
///    `32_767` iterations at default `32_768`, `0` syscalls) so normal multi-core and hybrid-core
///    barrier skew completes without kernel `sched_yield` migration/contention or `futex` latency;
/// 2. Cooperative yield (`thread::yield_now()` at the end of the active budget, or every `1_024`
///    steps if a caller explicitly configures `spin_iters > TIGHT_SPIN_CAP + 1`) so preempted or
///    oversubscribed sibling threads get scheduled cleanly before parking;
/// 3. OS condition-variable sleep (`0%` idle CPU) once the active budget expires.
#[cfg(not(miri))]
pub const DEFAULT_SPIN_ITERS: u32 = 32_768;

/// Reduced active wait iterations under Miri so interpreter execution exercises all three phases
/// (tight spin, `yield_now()`, and condition-variable parking) without excessive overhead.
#[cfg(miri)]
pub const DEFAULT_SPIN_ITERS: u32 = 4;

/// Maximum pure user-space `spin_loop()` iterations in Phase 1 before Phase 2 cooperative
/// `thread::yield_now()` backoff begins.
const TIGHT_SPIN_CAP: u32 = 32_767;

/// Power-of-2 bitmask controlling `spin_loop()` stride (`1_024` steps) between `thread::yield_now()`
/// calls during Phase 2 cooperative backoff.
const YIELD_SPIN_MASK: u32 = 1_023;

/// Executes one portable active-wait step (`0 <= spins_used < spin_iters` with `spin_iters > 0`):
/// pure user-space `spin_loop()` during Phase 1 (`spins_used < tight_limit`), transitioning into
/// cooperative `thread::yield_now()` at the tail of the active wait budget so OS-preempted or
/// oversubscribed peers can run without causing mid-barrier `sched_yield` storms.
#[inline]
fn backoff_step(spins_used: u32, spin_iters: u32) {
    let tight_limit = spin_iters.saturating_sub(1).min(TIGHT_SPIN_CAP);
    if spins_used < tight_limit || ((spins_used - tight_limit) & YIELD_SPIN_MASK) != 0 {
        core::hint::spin_loop();
    } else {
        thread::yield_now();
    }
}

/// Sentinel packed state published in [`Drop`] to instruct all worker threads to exit cleanly.
const SHUTDOWN_STATE: u64 = u64::MAX;

/// Maximum 48-bit epoch counter before packing `(epoch << 16) | active_workers`.
const MAX_PACKED_EPOCH: u64 = (u64::MAX >> 16) - 1;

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
    // dispatcher's stack before publishing `shared.state` with `Release`, and the dispatcher's
    // `EpochGuard` blocks stack-frame exit (even on unwind) until every armed worker publishes
    // matching `done_epoch` observed with `Acquire`.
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

/// Per-worker cache-isolated completion and cold-park synchronization state.
///
/// Broadcast dispatch uses a single shared `SharedState::state` cache line (`(epoch << 16) |
/// active_workers`) plus a 64-worker `parked_mask`, while each armed worker signals completion on
/// its own 128-byte [`CachePadded`] `done_epoch` line (eliminating 13-way `LOCK XADD` cache-line
/// serialization and per-worker dispatch fan-out writes).
struct WorkerSlot {
    /// Highest epoch completed by this worker (`0` initially).
    done_epoch: AtomicU64,
    /// Fallback parked flag used only when `worker_idx >= 64`.
    parked_hi: AtomicBool,
    /// Cold-path per-worker wakeup mutex and condvar (untouched while worker spins).
    wake_mu: Mutex<()>,
    wake_cv: Condvar,
}

impl WorkerSlot {
    fn new() -> Self {
        Self {
            done_epoch: AtomicU64::new(0),
            parked_hi: AtomicBool::new(false),
            wake_mu: Mutex::new(()),
            wake_cv: Condvar::new(),
        }
    }
}

/// Synchronization and job-publication state shared between dispatcher and background workers.
struct SharedState {
    spin_iters: u32,
    num_workers: usize,
    /// Single-cache-line broadcast state: `(epoch << 16) | (active_workers as u64)`, or
    /// `SHUTDOWN_STATE` (`u64::MAX`) on drop.
    state: CachePadded<AtomicU64>,
    /// Bitmask of parked workers `0..64` (`1 << w_idx` set while worker `w_idx` is parked).
    parked_mask: CachePadded<AtomicU64>,
    /// Count of parked workers with `w_idx >= 64` (`0` for all `<= 65`-thread pools).
    parked_extra: CachePadded<AtomicUsize>,
    /// Per-worker completion & wakeup slots indexed by `worker_tid - 1` (`0..num_workers`).
    workers: Box<[CachePadded<WorkerSlot>]>,
    /// Flag indicating the dispatcher thread is parked inside `done_cv.wait`.
    caller_parked: CachePadded<AtomicBool>,
    /// Active job descriptor written by dispatcher between epochs and read by armed workers.
    job: CacheLineAligned<UnsafeCell<RawJob>>,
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
// the dispatcher (serialized by `PoolRuntime::dispatch_lock`) writes `job` only before publishing
// `state = (next_epoch << 16) | active_workers` (`Release`) and resets `job` only after observing
// `workers[i].done_epoch == next_epoch` (`Acquire`) for every armed worker `i in 0..active_workers`
// (unarmed workers `i >= active_workers` never read `job` for that epoch). Armed workers only read
// `job` after `Acquire`-observing `(next_epoch, active_workers)` with `i < active_workers` and
// before `Release`-storing `done_epoch = next_epoch`.
#[allow(unsafe_code)]
unsafe impl Sync for SharedState {}

impl SharedState {
    fn new(num_workers: usize, spin_iters: u32) -> Self {
        let workers: Vec<CachePadded<WorkerSlot>> = (0..num_workers)
            .map(|_| CachePadded::new(WorkerSlot::new()))
            .collect();
        Self {
            spin_iters,
            num_workers,
            state: CachePadded::new(AtomicU64::new(0)),
            parked_mask: CachePadded::new(AtomicU64::new(0)),
            parked_extra: CachePadded::new(AtomicUsize::new(0)),
            workers: workers.into_boxed_slice(),
            caller_parked: CachePadded::new(AtomicBool::new(false)),
            job: CacheLineAligned::new(UnsafeCell::new(RawJob::idle())),
            done_mu: Mutex::new(()),
            done_cv: Condvar::new(),
            has_panic: AtomicBool::new(false),
            panic_slot: Mutex::new(None),
        }
    }
}

/// RAII barrier guard ensuring all armed workers finish reading the caller's stack task before
/// the dispatcher's stack frame can return or unwind.
struct EpochGuard<'a> {
    shared: &'a SharedState,
    expected_epoch: u64,
    active_workers: usize,
}

impl<'a> EpochGuard<'a> {
    #[inline]
    fn arm(shared: &'a SharedState, next_epoch: u64, active_workers: usize) -> Self {
        let guard = Self {
            shared,
            expected_epoch: next_epoch,
            active_workers,
        };
        let packed = (next_epoch << 16) | (active_workers as u64);
        shared.state.store(packed, Ordering::Release);
        // Full `SeqCst` store-load barrier pairing with each worker's cold-path `parked_mask` +
        // `SeqCst` fence + `state.load(Acquire)` Dekker protocol to prevent lost wakeups.
        core::sync::atomic::fence(Ordering::SeqCst);

        let active_mask = if active_workers >= 64 {
            u64::MAX
        } else {
            (1u64 << active_workers) - 1
        };
        let mut parked_active = shared.parked_mask.load(Ordering::Acquire) & active_mask;
        while parked_active != 0 {
            let w_idx = parked_active.trailing_zeros() as usize;
            parked_active &= parked_active - 1;
            let slot = &shared.workers[w_idx].value;
            let _wake_guard = slot.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
            slot.wake_cv.notify_one();
        }
        if active_workers > 64 && shared.parked_extra.load(Ordering::Acquire) != 0 {
            for w_idx in 64..active_workers {
                let slot = &shared.workers[w_idx].value;
                if slot.parked_hi.load(Ordering::Acquire) {
                    let _wake_guard = slot.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
                    slot.wake_cv.notify_one();
                }
            }
        }
        guard
    }
}

impl Drop for EpochGuard<'_> {
    fn drop(&mut self) {
        let expected_ep = self.expected_epoch;
        let spin_iters = self.shared.spin_iters;
        // Share one epoch-level active-wait budget across all armed workers so total caller
        // spin+yield time per barrier is strictly bounded by `spin_iters`, never multiplied by
        // `active_workers` under preemption or oversubscription.
        let mut spins_used: u32 = 0;
        let mut first_unfinished: Option<usize> = None;

        for w_idx in 0..self.active_workers {
            let slot = &self.shared.workers[w_idx].value;
            while slot.done_epoch.load(Ordering::Acquire) != expected_ep {
                if spins_used < spin_iters {
                    backoff_step(spins_used, spin_iters);
                    spins_used += 1;
                } else {
                    first_unfinished = Some(w_idx);
                    break;
                }
            }
            if first_unfinished.is_some() {
                break;
            }
        }

        if let Some(start_w_idx) = first_unfinished {
            let mut guard = self
                .shared
                .done_mu
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            self.shared.caller_parked.store(true, Ordering::Release);
            core::sync::atomic::fence(Ordering::SeqCst);
            for w_idx in start_w_idx..self.active_workers {
                let slot = &self.shared.workers[w_idx].value;
                while slot.done_epoch.load(Ordering::Acquire) != expected_ep {
                    guard = self
                        .shared
                        .done_cv
                        .wait(guard)
                        .unwrap_or_else(|e| e.into_inner());
                }
            }
            self.shared.caller_parked.store(false, Ordering::Relaxed);
            drop(guard);
        }

        let job_ptr = self.shared.job.value.get();
        #[allow(unsafe_code)]
        {
            // SAFETY: `workers[w_idx].done_epoch == expected_ep` has been observed with `Acquire`
            // for every armed worker `w_idx in 0..active_workers`, synchronizing-with each armed
            // worker's `done_epoch.store(active_ep, Release)`, while unarmed workers never read
            // `job` in this epoch and the dispatcher holds `dispatch_lock`. No worker can read
            // `job` until a subsequent epoch publishes a new `state`.
            unsafe {
                job_ptr.write(RawJob::idle());
            }
        }
    }
}

fn worker_main(shared: Arc<SharedState>, pool_id: u64, worker_tid: usize) {
    let _tls_guard = TlsPoolGuard::push(pool_id);
    let w_idx = worker_tid - 1;
    let slot = &shared.workers[w_idx].value;
    let my_bit: u64 = if w_idx < 64 { 1u64 << w_idx } else { 0 };
    let mut last_epoch: u64 = 0;

    loop {
        let mut spins_used: u32 = 0;
        let active_ep = loop {
            let st = shared.state.load(Ordering::Acquire);
            if st == SHUTDOWN_STATE {
                return;
            }
            let ep = st >> 16;
            let act = (st & 0xFFFF) as usize;
            if ep != last_epoch {
                if w_idx < act {
                    break ep;
                }
                // Subset epoch excluding this worker: advance `last_epoch` without resetting
                // `spins_used` so excess workers park cleanly once their spin budget expires.
                last_epoch = ep;
            }
            if spins_used < shared.spin_iters {
                backoff_step(spins_used, shared.spin_iters);
                spins_used += 1;
                continue;
            }

            let mut guard = slot.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
            if my_bit != 0 {
                shared.parked_mask.fetch_or(my_bit, Ordering::Release);
            } else {
                slot.parked_hi.store(true, Ordering::Release);
                shared.parked_extra.fetch_add(1, Ordering::Release);
            }
            core::sync::atomic::fence(Ordering::SeqCst);

            let woken_ep = loop {
                let st_now = shared.state.load(Ordering::Acquire);
                if st_now == SHUTDOWN_STATE {
                    if my_bit != 0 {
                        shared.parked_mask.fetch_and(!my_bit, Ordering::Relaxed);
                    } else {
                        slot.parked_hi.store(false, Ordering::Relaxed);
                        shared.parked_extra.fetch_sub(1, Ordering::Relaxed);
                    }
                    return;
                }
                let ep_now = st_now >> 16;
                let act_now = (st_now & 0xFFFF) as usize;
                if ep_now != last_epoch {
                    if w_idx < act_now {
                        break ep_now;
                    }
                    last_epoch = ep_now;
                }
                guard = slot.wake_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            };

            if my_bit != 0 {
                shared.parked_mask.fetch_and(!my_bit, Ordering::Relaxed);
            } else {
                slot.parked_hi.store(false, Ordering::Relaxed);
                shared.parked_extra.fetch_sub(1, Ordering::Relaxed);
            }
            drop(guard);
            break woken_ep;
        };

        let job_ptr = shared.job.value.get();
        #[allow(unsafe_code)]
        let job = {
            // SAFETY: Observing `(active_ep, act)` with `w_idx < act` on `shared.state` via
            // `Acquire` synchronizes-with the dispatcher's `state.store(packed, Release)` after
            // writing `shared.job`, and `slot.done_epoch` has not yet been updated to `active_ep`.
            unsafe { job_ptr.read() }
        };

        let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let run = job.run_worker;
            let ctx = job.ctx;
            #[allow(unsafe_code)]
            {
                // SAFETY: `job` was read within the synchronized epoch prior to storing
                // `slot.done_epoch`; `ctx` points to a live `Sync` task on the dispatcher's stack
                // kept alive by `EpochGuard`, and `worker_tid` uniquely identifies this worker.
                unsafe { run(ctx, worker_tid) };
            }
        }));

        if let Err(payload) = res {
            let mut p_slot = shared.panic_slot.lock().unwrap_or_else(|e| e.into_inner());
            let leftover = if p_slot.is_none() {
                *p_slot = Some(payload);
                None
            } else {
                Some(payload)
            };
            drop(p_slot);
            shared.has_panic.store(true, Ordering::Relaxed);
            if let Some(extra) = leftover {
                let _ = std::panic::catch_unwind(AssertUnwindSafe(move || drop(extra)));
            }
        }

        last_epoch = active_ep;

        slot.done_epoch.store(active_ep, Ordering::Release);
        core::sync::atomic::fence(Ordering::SeqCst);
        if shared.caller_parked.load(Ordering::Acquire) {
            let _done_guard = shared.done_mu.lock().unwrap_or_else(|e| e.into_inner());
            shared.done_cv.notify_one();
        }
    }
}

struct PoolRuntime {
    shared: Arc<SharedState>,
    /// Serializes concurrent external dispatches and holds the monotonic pool epoch counter.
    dispatch_lock: Mutex<u64>,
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
                dispatch_lock: Mutex::new(0u64),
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
        if !self.try_dispatch_task(&task, active_threads) {
            let _inline_guard = TlsPoolGuard::push(self.pool_id);
            f(0..len);
        }
    }

    /// Dynamic work-claiming fork-join over `0..len` in chunks of `chunk_size.max(1)`.
    ///
    /// Passes `(thread_id, chunk_range)` where `0 <= thread_id < self.num_threads()`.
    /// Fast cores claim consecutive chunks via an atomic cursor without stalling behind slower
    /// cores, while waking at most `len.div_ceil(chunk_size.max(1))` threads.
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
        let active_threads = self.num_threads.min(len.div_ceil(step));
        if active_threads <= 1 || is_pool_active(self.pool_id) {
            f(0, 0..len);
            return;
        }

        let task = DynamicTask {
            len,
            step,
            use_fast_fetch_add: len <= usize::MAX / (active_threads + 2),
            next_idx: CachePadded::new(AtomicUsize::new(0)),
            f: &f,
        };
        if !self.try_dispatch_task(&task, active_threads) {
            let _inline_guard = TlsPoolGuard::push(self.pool_id);
            f(0, 0..len);
        }
    }

    /// Executes `f(thread_id, active_threads)` once for each `thread_id` in
    /// `0..self.num_threads().min(max_threads)`, leaving excess workers parked.
    ///
    /// - If `max_threads == 0`, returns immediately without invoking `f`.
    /// - If `self.num_threads().min(max_threads) == 1`, executes `f(0, 1)` inline with zero
    ///   synchronization.
    /// - If called re-entrantly from within this pool, executes
    ///   `for tid in 0..active_threads { f(tid, active_threads); }` sequentially on the calling
    ///   thread to uphold the execution contract without deadlocking.
    pub fn broadcast_up_to<F>(&self, max_threads: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if max_threads == 0 {
            return;
        }
        let active_threads = self.num_threads.min(max_threads);
        if active_threads == 1 {
            f(0, 1);
            return;
        }
        if is_pool_active(self.pool_id) {
            for tid in 0..active_threads {
                f(tid, active_threads);
            }
            return;
        }

        let task = BroadcastTask {
            num_threads: active_threads,
            f: &f,
        };
        if !self.try_dispatch_task(&task, active_threads) {
            let _inline_guard = TlsPoolGuard::push(self.pool_id);
            for tid in 0..active_threads {
                f(tid, active_threads);
            }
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
        self.broadcast_up_to(self.num_threads, f);
    }

    /// Dispatches a stack-allocated task across thread `0` and the first `active_threads - 1`
    /// background worker threads, leaving remaining workers undisturbed.
    ///
    /// Returns `false` only when called from within another active pool while this pool's
    /// `dispatch_lock` is already held elsewhere, instructing the caller to fall back to inline
    /// execution to avoid cross-pool AB-BA deadlocks.
    fn try_dispatch_task<T: WorkerTask>(&self, task: &T, active_threads: usize) -> bool {
        let Some(runtime) = self.runtime.as_ref() else {
            task.exec(0);
            return true;
        };
        let active_workers = active_threads
            .saturating_sub(1)
            .min(runtime.shared.num_workers);
        if active_workers == 0 {
            task.exec(0);
            return true;
        }

        let nested = is_any_pool_active();
        let mut epoch_counter = if nested {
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
        let next_epoch = epoch_counter.wrapping_add(1);
        assert!(
            next_epoch <= MAX_PACKED_EPOCH,
            "ThreadPool epoch counter exhausted"
        );
        *epoch_counter = next_epoch;

        let epoch_task = EpochTask {
            task,
            ancestors: ancestors.as_ref(),
        };
        let raw_job = RawJob::from_task(&epoch_task);
        let job_ptr = shared.job.value.get();
        #[allow(unsafe_code)]
        {
            // SAFETY: Caller holds `dispatch_lock` and no worker is active in an epoch
            // (all previously armed workers synchronized via their `done_epoch` before the
            // prior epoch ended).
            unsafe {
                job_ptr.write(raw_job);
            }
        }

        let epoch_guard = EpochGuard::arm(shared, next_epoch, active_workers);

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
        drop(epoch_counter);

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
            runtime
                .shared
                .state
                .store(SHUTDOWN_STATE, Ordering::Release);
            core::sync::atomic::fence(Ordering::SeqCst);
            let mut parked_lo = runtime.shared.parked_mask.load(Ordering::Acquire);
            while parked_lo != 0 {
                let w_idx = parked_lo.trailing_zeros() as usize;
                parked_lo &= parked_lo - 1;
                let slot = &runtime.shared.workers[w_idx].value;
                let _wake_guard = slot.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
                slot.wake_cv.notify_one();
            }
            if runtime.shared.num_workers > 64
                && runtime.shared.parked_extra.load(Ordering::Acquire) != 0
            {
                for slot_padded in runtime.shared.workers.iter().skip(64) {
                    let slot = &slot_padded.value;
                    if slot.parked_hi.load(Ordering::Acquire) {
                        let _wake_guard = slot.wake_mu.lock().unwrap_or_else(|e| e.into_inner());
                        slot.wake_cv.notify_one();
                    }
                }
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
        assert_eq!(runtime.shared.state.load(Ordering::Acquire), 0);
        for slot in runtime.shared.workers.iter() {
            assert_eq!(slot.value.done_epoch.load(Ordering::Acquire), 0);
        }
    }

    #[test]
    fn pool_subset_dispatch_leaves_excess_workers_undisturbed() {
        let pool = ThreadPool::with_spin_iters(6, 0).expect("6T spin=0 pool must succeed");
        thread::yield_now();

        let mask = AtomicUsize::new(0);
        pool.broadcast_up_to(0, |_, _| {
            mask.fetch_or(1, Ordering::Relaxed);
        });
        assert_eq!(mask.load(Ordering::Relaxed), 0);

        pool.broadcast_up_to(1, |tid, n| {
            assert_eq!(tid, 0);
            assert_eq!(n, 1);
            mask.fetch_or(1, Ordering::Relaxed);
        });
        assert_eq!(mask.load(Ordering::Relaxed), 1);

        mask.store(0, Ordering::Relaxed);
        pool.broadcast_up_to(3, |tid, n| {
            assert_eq!(n, 3);
            assert!(tid < 3);
            mask.fetch_or(1usize << tid, Ordering::Relaxed);
        });
        assert_eq!(mask.load(Ordering::Relaxed), 0b111);

        // Only workers 0 and 1 (threads 1 and 2) executed epoch 1; workers 2..5 stayed at 0!
        let runtime = pool.runtime.as_ref().expect("6T pool has runtime");
        assert_eq!(
            runtime.shared.workers[0]
                .value
                .done_epoch
                .load(Ordering::Acquire),
            1
        );
        assert_eq!(
            runtime.shared.workers[1]
                .value
                .done_epoch
                .load(Ordering::Acquire),
            1
        );
        for w_idx in 2..5 {
            assert_eq!(
                runtime.shared.workers[w_idx]
                    .value
                    .done_epoch
                    .load(Ordering::Acquire),
                0
            );
        }

        // `for_each_dynamic` with 2 chunks on a 6T pool runs only 2 threads (worker 0).
        let dyn_sum = AtomicUsize::new(0);
        pool.for_each_dynamic(10, 5, |tid, range| {
            assert!(tid < 2, "expected tid < 2, got {tid}");
            dyn_sum.fetch_add(range.sum::<usize>(), Ordering::Relaxed);
        });
        assert_eq!(dyn_sum.load(Ordering::Relaxed), (0..10).sum::<usize>());
        assert_eq!(
            runtime.shared.workers[0]
                .value
                .done_epoch
                .load(Ordering::Acquire),
            2
        );
        assert_eq!(
            runtime.shared.workers[1]
                .value
                .done_epoch
                .load(Ordering::Acquire),
            1
        );

        // Subsequent full-width `broadcast` wakes all 5 workers cleanly to epoch 3.
        let full_mask = AtomicUsize::new(0);
        pool.broadcast(|tid, n| {
            assert_eq!(n, 6);
            full_mask.fetch_or(1usize << tid, Ordering::Relaxed);
        });
        assert_eq!(full_mask.load(Ordering::Relaxed), (1usize << 6) - 1);
        for w_idx in 0..5 {
            assert_eq!(
                runtime.shared.workers[w_idx]
                    .value
                    .done_epoch
                    .load(Ordering::Acquire),
                3
            );
        }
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
        assert!(pool.try_dispatch_task(&guarded_task, pool.num_threads()));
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

    #[test]
    fn pool_multiphase_spin_yield_park_budgets_and_multi_straggler_barrier() {
        #[cfg(miri)]
        let budgets = [0u32, 1, 4, 8];
        #[cfg(not(miri))]
        let budgets = [0u32, 1, 4, 16, 512, DEFAULT_SPIN_ITERS];

        for &spin_iters in &budgets {
            let pool = ThreadPool::with_spin_iters(4, spin_iters).expect("4T pool must succeed");
            assert_eq!(pool.spin_iters(), spin_iters);

            for round in 0..8usize {
                if round % 3 == 0 {
                    thread::yield_now();
                }
                let mask = AtomicUsize::new(0);
                pool.broadcast(|tid, n| {
                    assert_eq!(n, 4);
                    // Delay multiple workers (`tid == 1` and `tid == 3`) so the caller exercises
                    // shared-budget spin -> yield -> single-lock park drain across stragglers.
                    if tid == 1 || tid == 3 {
                        for _ in 0..(1 + (round % 3)) {
                            thread::yield_now();
                        }
                    }
                    mask.fetch_or(1usize << tid, Ordering::Relaxed);
                });
                assert_eq!(mask.load(Ordering::Relaxed), 0b1111);
            }
        }
    }
}
