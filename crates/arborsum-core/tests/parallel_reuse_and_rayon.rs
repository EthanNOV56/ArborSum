//! Integration tests for Issue #26: reusable `ThreadPool`, bounded process-wide warm cache,
//! concurrent contention / channel-bridge deadlock-freedom, optional `rayon` backend, 4x4
//! nesting matrix, `PerThreadScratch` strict disjointness, and `0`-ULP determinism.
#![cfg(not(miri))]
#![forbid(unsafe_code)]

use core::sync::atomic::{AtomicUsize, Ordering};
use std::collections::HashSet;
use std::sync::{Arc, Barrier, Mutex, mpsc};
use std::thread::{self, ThreadId};
use std::time::Duration;

use arborsum_core::config::ParallelismConfig;
use arborsum_core::parallel::{CpuTopology, MAX_POOL_THREADS, ParallelBackend, ThreadPool};

/// Serializes cache-sensitive integration tests within this binary so `clear_cache()` tests
/// observe deterministic state.
static CACHE_TEST_LOCK: Mutex<()> = Mutex::new(());

fn collect_worker_thread_ids(pool: &ThreadPool) -> HashSet<ThreadId> {
    let ids = Mutex::new(HashSet::new());
    pool.broadcast(|tid, _| {
        if tid > 0 {
            ids.lock().unwrap().insert(thread::current().id());
        }
    });
    ids.into_inner().unwrap()
}

#[test]
fn cached_pool_reuses_identical_os_worker_threads_zero_spawns() {
    let _lock = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ThreadPool::clear_cache();

    let p1 = ThreadPool::cached(4).expect("cached 4T");
    assert_eq!(p1.backend(), ParallelBackend::Native);
    let first_ids = collect_worker_thread_ids(&p1);
    assert_eq!(first_ids.len(), 3, "4T pool has 3 background OS workers");
    drop(p1);

    for _ in 0..25 {
        let p = ThreadPool::cached(4).expect("cached 4T reuse");
        let ids = collect_worker_thread_ids(&p);
        assert_eq!(
            ids, first_ids,
            "repeated ThreadPool::cached(4) must reuse exact same OS threads (0 spawns)"
        );
        drop(p);
    }

    // Also verify `from_config_cached` and `from_config_with_backend(Native)` reuse warm threads.
    let cfg = ParallelismConfig::new().with_threads(4);
    let p_cfg = ThreadPool::from_config_cached(&cfg).expect("from_config_cached");
    assert_eq!(collect_worker_thread_ids(&p_cfg), first_ids);
    drop(p_cfg);

    let p_bk = ThreadPool::from_config_with_backend(&cfg, ParallelBackend::Native)
        .expect("from_config_with_backend");
    assert_eq!(collect_worker_thread_ids(&p_bk), first_ids);
    drop(p_bk);

    ThreadPool::clear_cache();
}

#[test]
fn clone_and_isolated_drop_lifecycle() {
    let p1 = ThreadPool::new(4).expect("isolated 4T");
    let worker_ids = collect_worker_thread_ids(&p1);
    assert_eq!(worker_ids.len(), 3);

    let p2 = p1.clone();
    let p3 = p2.clone();
    assert_eq!(collect_worker_thread_ids(&p2), worker_ids);
    assert_eq!(collect_worker_thread_ids(&p3), worker_ids);

    drop(p1);
    drop(p2);

    // Remaining clone keeps workers alive and responsive until last handle drops.
    let sum = AtomicUsize::new(0);
    p3.for_each_range(128, 8, |r| {
        sum.fetch_add(r.sum::<usize>(), Ordering::Relaxed);
    });
    assert_eq!(sum.load(Ordering::Relaxed), (0..128).sum::<usize>());
    drop(p3);
}

#[test]
fn bounded_cache_eviction_sweep_and_oversized_bypass() {
    let _lock = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ThreadPool::clear_cache();

    let host_par = CpuTopology::get()
        .available_parallelism()
        .clamp(1, MAX_POOL_THREADS);
    let max_budget = host_par.saturating_mul(2);

    // Sweep across many thread counts; bounded cache evicts idle LRU entries cleanly.
    for n in 2..=24usize.min(MAX_POOL_THREADS) {
        let p = ThreadPool::cached(n).expect("cached n");
        let count = AtomicUsize::new(0);
        p.broadcast(|_, _| {
            count.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(count.load(Ordering::Relaxed), n);
        drop(p);
    }

    // Oversized request (`n - 1 > 2 * host_par`) bypasses cache cleanly and joins on drop.
    let oversized_n = (max_budget + 2).min(MAX_POOL_THREADS);
    let over = ThreadPool::cached(oversized_n).expect("oversized cached");
    let count = AtomicUsize::new(0);
    over.broadcast(|_, _| {
        count.fetch_add(1, Ordering::Relaxed);
    });
    assert_eq!(count.load(Ordering::Relaxed), oversized_n);
    drop(over);

    ThreadPool::clear_cache();
}

#[test]
fn concurrent_external_callers_on_cached_pool_no_starvation_or_deadlock() {
    let _lock = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ThreadPool::clear_cache();

    let start = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for t in 0..8usize {
        let start = Arc::clone(&start);
        handles.push(thread::spawn(move || {
            start.wait();
            for iter in 0..20usize {
                let pool = if (t + iter).is_multiple_of(2) {
                    ThreadPool::cached(4).expect("cached 4")
                } else {
                    ThreadPool::from_config_cached(&ParallelismConfig::default())
                        .expect("from_config_cached")
                };
                let sum = AtomicUsize::new(0);
                match iter % 3 {
                    0 => pool.for_each_range(64, 4, |r| {
                        sum.fetch_add(r.sum::<usize>(), Ordering::Relaxed);
                    }),
                    1 => pool.for_each_dynamic(64, 4, |_tid, r| {
                        sum.fetch_add(r.sum::<usize>(), Ordering::Relaxed);
                    }),
                    _ => {
                        let b = AtomicUsize::new(0);
                        pool.broadcast(|_, _| {
                            b.fetch_add(1, Ordering::Relaxed);
                        });
                        assert_eq!(b.load(Ordering::Relaxed), pool.num_threads());
                        continue;
                    }
                }
                assert_eq!(sum.load(Ordering::Relaxed), (0..64).sum::<usize>());
            }
        }));
    }
    for h in handles {
        h.join().expect("external caller thread must not panic");
    }

    ThreadPool::clear_cache();
}

#[test]
fn channel_bridge_under_saturated_cache_never_deadlocks() {
    let _lock = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    ThreadPool::clear_cache();

    // Saturate cache budget with active leases of width `host_par` so helper thread `H` is
    // forced to share an already-leased `PoolOrigin::Cached` slot whose `dispatch_lock` is held.
    let host_par = CpuTopology::get().available_parallelism().clamp(2, 16);
    let lease_a = ThreadPool::cached(host_par).expect("lease a");
    let lease_b = ThreadPool::cached(host_par).expect("lease b");
    let lease_c = ThreadPool::cached(host_par).expect("lease c");

    let (done_tx, done_rx) = mpsc::channel();
    let watchdog = thread::spawn(move || {
        // Hold `lease_a`'s `dispatch_lock` inside a live epoch while waiting on helper thread `H`.
        lease_a.broadcast(|tid, _| {
            if tid == 0 {
                let (reply_tx, reply_rx) = mpsc::channel();
                let helper = thread::spawn(move || {
                    for _ in 0..16 {
                        let p = ThreadPool::cached(host_par).expect("helper cached");
                        let sum = AtomicUsize::new(0);
                        p.for_each_range(32, 4, |r| {
                            sum.fetch_add(r.sum::<usize>(), Ordering::Relaxed);
                        });
                        assert_eq!(sum.load(Ordering::Relaxed), (0..32).sum::<usize>());
                    }
                    reply_tx.send(42usize).unwrap();
                });
                assert_eq!(reply_rx.recv_timeout(Duration::from_secs(10)), Ok(42));
                helper.join().unwrap();
            }
        });
        drop(lease_c);
        drop(lease_b);
        drop(lease_a);
        done_tx.send(()).unwrap();
    });

    done_rx
        .recv_timeout(Duration::from_secs(15))
        .expect("channel-bridge cached pool test must never deadlock");
    watchdog.join().unwrap();
    ThreadPool::clear_cache();
}

#[cfg(feature = "rayon")]
mod rayon_suite {
    use super::*;
    use arborsum_core::arena::PerThreadScratch;
    use arborsum_core::config::{BinningConfig, DeterminismConfig};
    use arborsum_core::dataset::{
        ColMajorView, CsrView, QuantizedDataset, RowBlockView, RowMajorView,
    };
    use arborsum_core::parallel::{in_outer_rayon_worker, is_in_parallel_worker};
    use arborsum_core::rng::Xoshiro256PlusPlus;
    use arborsum_core::tree::{FlatTree, PostTransform, TreeEnsemble, TreeNode};
    use arborsum_core::types::FeatureKind;
    use core::cell::Cell;
    use rayon::prelude::*;

    #[test]
    fn rayon_4x4_nesting_matrix_zero_deadlock_and_zero_oversubscription() {
        let _lock = CACHE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        ThreadPool::clear_cache();

        assert!(!in_outer_rayon_worker());
        assert!(!is_in_parallel_worker());

        // Cell 1: `Rayon par_iter -> ArborSum Native (num_threads: None)` collapses to 1T inline.
        let cell1: Vec<usize> = (0..12usize)
            .into_par_iter()
            .map(|i| {
                assert!(in_outer_rayon_worker());
                assert!(is_in_parallel_worker());
                assert_eq!(
                    ThreadPool::resolve_effective_threads(&ParallelismConfig::default()).unwrap(),
                    1
                );
                let p_iso = ThreadPool::from_config(&ParallelismConfig::default()).unwrap();
                assert_eq!(p_iso.num_threads(), 1);
                let p_cached =
                    ThreadPool::from_config_cached(&ParallelismConfig::default()).unwrap();
                assert_eq!(p_cached.num_threads(), 1);
                let sum = AtomicUsize::new(0);
                p_cached.for_each_range(32, 4, |r| {
                    sum.fetch_add(r.sum::<usize>(), Ordering::Relaxed);
                });
                sum.load(Ordering::Relaxed) + i
            })
            .collect();
        for (i, &val) in cell1.iter().enumerate() {
            assert_eq!(val, (0..32).sum::<usize>() + i);
        }

        // Cell 2: `Rayon par_iter -> ArborSum Native (Some(4))` bounded cached torture.
        let cell2: Vec<usize> = (0..8usize)
            .into_par_iter()
            .map(|_| {
                let cfg = ParallelismConfig::new().with_threads(4);
                let p = ThreadPool::from_config_cached(&cfg).unwrap();
                assert_eq!(p.num_threads(), 4);
                let sum = AtomicUsize::new(0);
                p.for_each_dynamic(64, 4, |_tid, r| {
                    sum.fetch_add(r.sum::<usize>(), Ordering::Relaxed);
                });
                sum.load(Ordering::Relaxed)
            })
            .collect();
        assert!(cell2.iter().all(|&s| s == (0..64).sum::<usize>()));

        // Cell 3: `Rayon par_iter -> ArborSum Rayon` (auto 1T, explicit 4T, custom install(3)).
        let cell3: Vec<usize> = (0..8usize)
            .into_par_iter()
            .map(|_| {
                let auto = ThreadPool::rayon_from_config(&ParallelismConfig::default()).unwrap();
                assert_eq!(auto.num_threads(), 1);
                assert_eq!(auto.backend(), ParallelBackend::Rayon);

                let explicit = ThreadPool::rayon(4).unwrap();
                let sum = AtomicUsize::new(0);
                explicit.for_each_range(40, 4, |r| {
                    sum.fetch_add(r.sum::<usize>(), Ordering::Relaxed);
                });
                sum.load(Ordering::Relaxed)
            })
            .collect();
        assert!(cell3.iter().all(|&s| s == (0..40).sum::<usize>()));

        let custom = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .expect("custom 3T rayon pool");
        custom.install(|| {
            let cur = ThreadPool::rayon_current();
            assert_eq!(cur.num_threads(), 3);
            assert_eq!(cur.backend(), ParallelBackend::Rayon);
            let mask = AtomicUsize::new(0);
            cur.broadcast(|tid, n| {
                assert_eq!(n, 3);
                mask.fetch_or(1usize << tid, Ordering::Relaxed);
            });
            assert_eq!(mask.load(Ordering::Relaxed), 0b111);
        });

        // Cell 4 (Target 4b cross-thread AB-BA deadlock regression):
        // `Native(&pool_a) -> Rayon par_iter -> &pool_a`!
        let pool_a = ThreadPool::new(4).expect("native pool_a");
        let total_4b = AtomicUsize::new(0);
        pool_a.broadcast(|_, _| {
            let inner: usize = (0..8usize)
                .into_par_iter()
                .map(|_| {
                    // On Rayon worker threads, `pool_a.pool_id` is NOT in TLS, but
                    // `in_outer_rayon_worker()` forces `try_lock` inline fallback -> zero deadlock!
                    let s = AtomicUsize::new(0);
                    pool_a.for_each_range(16, 2, |r| {
                        s.fetch_add(r.sum::<usize>(), Ordering::Relaxed);
                    });
                    let b = AtomicUsize::new(0);
                    pool_a.broadcast(|_, _| {
                        b.fetch_add(1, Ordering::Relaxed);
                    });
                    assert_eq!(b.load(Ordering::Relaxed), 4);
                    // Also verify `from_config_cached(None)` inside Cell 4 collapses to 1T.
                    let nested =
                        ThreadPool::from_config_cached(&ParallelismConfig::default()).unwrap();
                    assert_eq!(nested.num_threads(), 1);
                    // And explicit Rayon inside Cell 4 works seamlessly.
                    let r_pool = ThreadPool::rayon(3).unwrap();
                    let rs = AtomicUsize::new(0);
                    r_pool.for_each_dynamic(12, 2, |_tid, r| {
                        rs.fetch_add(r.sum::<usize>(), Ordering::Relaxed);
                    });
                    s.load(Ordering::Relaxed) + rs.load(Ordering::Relaxed)
                })
                .sum();
            total_4b.fetch_add(inner, Ordering::Relaxed);
        });
        assert_eq!(
            total_4b.load(Ordering::Relaxed),
            4 * 8 * ((0..16).sum::<usize>() + (0..12).sum::<usize>())
        );

        ThreadPool::clear_cache();
    }

    #[test]
    fn rayon_per_thread_scratch_reentrant_steal_subset_and_panic_safety() {
        struct LocalAcc {
            val: Cell<u64>,
            chunks: Cell<usize>,
        }
        impl Default for LocalAcc {
            fn default() -> Self {
                Self {
                    val: Cell::new(0),
                    chunks: Cell::new(0),
                }
            }
        }

        let pool = ThreadPool::rayon(16).expect("16-slot rayon pool");
        let mut scratch = PerThreadScratch::<LocalAcc>::try_new_default(16).unwrap();

        // Force heavy Counterexample C work-stealing with nested `rayon::join`.
        scratch
            .for_each_dynamic(&pool, 128, 1, |tid, slot, range| {
                assert!(tid < 16);
                let (x, y) = rayon::join(|| range.start as u64, || range.end as u64);
                slot.val.set(slot.val.get() + x + y);
                slot.chunks.set(slot.chunks.get() + 1);
            })
            .unwrap();
        assert_eq!(scratch.iter().map(|s| s.chunks.get()).sum::<usize>(), 128);
        assert_eq!(
            scratch.iter().map(|s| s.val.get()).sum::<u64>(),
            (0..128u64).map(|i| 2 * i + 1).sum::<u64>()
        );

        // Subset dispatch (`len = 3 < 16`) must leave slots `3..16` completely untouched.
        for s in scratch.iter_mut() {
            s.val.set(0);
            s.chunks.set(0);
        }
        scratch
            .for_each_dynamic(&pool, 3, 1, |tid, slot, range| {
                assert!(tid < 3);
                slot.val.set(slot.val.get() + (range.start as u64) + 10);
                slot.chunks.set(slot.chunks.get() + 1);
            })
            .unwrap();
        for s in scratch.iter().skip(3) {
            assert_eq!(s.chunks.get(), 0);
            assert_eq!(s.val.get(), 0);
        }
        assert_eq!(scratch.iter().take(3).map(|s| s.val.get()).sum::<u64>(), 33);

        // Multi-slot panic propagation on `ThreadPool::rayon(8)`.
        let pool8 = ThreadPool::rayon(8).unwrap();
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let local_arr: [u64; 32] = core::array::from_fn(|i| i as u64);
            pool8.broadcast(|tid, _| {
                if tid == 1 || tid == 4 || tid == 7 {
                    panic!("multi-rayon-boom");
                }
                let sum: u64 = local_arr.iter().sum();
                assert_eq!(sum, (0..32u64).sum());
            });
        }));
        assert!(res.is_err());
    }

    #[test]
    fn core_inference_and_quantization_zero_ulp_native_vs_rayon() {
        let n_rows = 1200usize;
        let n_cols = 8usize;
        let mut rng = Xoshiro256PlusPlus::from_seed(0x26_DEAD_BEEF);

        let mut x = vec![0.0_f32; n_rows * n_cols];
        for (i, v) in x.iter_mut().enumerate() {
            *v = if i % 19 == 0 {
                f32::NAN
            } else if i % 7 == 0 {
                0.0
            } else {
                ((rng.next_f64() - 0.5) * 6.0) as f32
            };
        }
        let mut cm = vec![0.0_f32; n_rows * n_cols];
        let mut csr_indptr = vec![0usize; n_rows + 1];
        let mut csr_indices = Vec::new();
        let mut csr_values = Vec::new();
        for r in 0..n_rows {
            for c in 0..n_cols {
                let v = x[r * n_cols + c];
                cm[c * n_rows + r] = v;
                if v.is_nan() || v != 0.0 {
                    csr_indices.push(c as u32);
                    csr_values.push(v);
                }
            }
            csr_indptr[r + 1] = csr_indices.len();
        }

        let rm_view = RowBlockView::from(RowMajorView::try_new(&x, n_rows, n_cols).unwrap());
        let cm_view = RowBlockView::from(ColMajorView::try_new(&cm, n_rows, n_cols).unwrap());
        let csr_view = RowBlockView::from(
            CsrView::try_new(n_rows, n_cols, &csr_indptr, &csr_indices, &csr_values).unwrap(),
        );

        let n_trees = 64usize;
        let trees: Vec<FlatTree> = (0..n_trees)
            .map(|t| {
                FlatTree::try_new(
                    n_cols,
                    &[
                        TreeNode::numerical_split(
                            (t % n_cols) as u32,
                            -0.4 + (t as f64) * 0.01,
                            1,
                            2,
                            t.is_multiple_of(2),
                            0,
                        ),
                        TreeNode::numerical_split(
                            ((t + 3) % n_cols) as u32,
                            0.3,
                            3,
                            4,
                            !t.is_multiple_of(2),
                            1,
                        ),
                        TreeNode::leaf(0.5 - (t as f64) * 0.005, 0, 1),
                        TreeNode::leaf(-0.25 + (t as f64) * 0.003, 1, 2),
                        TreeNode::leaf(0.75 - (t as f64) * 0.002, 2, 2),
                    ],
                    None,
                    Vec::new(),
                )
                .unwrap()
            })
            .collect();
        let ens = TreeEnsemble::try_new(n_cols, vec![0.1], PostTransform::Sigmoid, trees).unwrap();

        let p_1t = ThreadPool::new(1).unwrap();
        let p_nat4 = ThreadPool::new(4).unwrap();
        let p_ray4 = ThreadPool::rayon(4).unwrap();
        let p_ray16 = ThreadPool::rayon(16).unwrap();

        for view in [rm_view, cm_view, csr_view] {
            let mut ref_pred = vec![0.0_f64; n_rows];
            ens.predict_block_into(view, false, &mut ref_pred, &p_1t)
                .unwrap();
            let mut ref_leaves = vec![0u32; n_rows * n_trees];
            ens.predict_leaf_matrix_into(view, &mut ref_leaves, &p_1t)
                .unwrap();

            for pool in [&p_nat4, &p_ray4, &p_ray16] {
                let mut pred = vec![0.0_f64; n_rows];
                ens.predict_block_into(view, false, &mut pred, pool)
                    .unwrap();
                for (i, (&a, &b)) in ref_pred.iter().zip(pred.iter()).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "0-ULP mismatch at row {i}");
                }

                let mut leaves = vec![0u32; n_rows * n_trees];
                ens.predict_leaf_matrix_into(view, &mut leaves, pool)
                    .unwrap();
                assert_eq!(leaves, ref_leaves);
            }
        }

        // QuantizedDataset::from_block 0-ULP parity across 1T, Native(4), Rayon(4), Rayon(16).
        let kinds = vec![FeatureKind::Numerical; n_cols];
        let bcfg = BinningConfig::default();
        let det = DeterminismConfig {
            deterministic: true,
            ..DeterminismConfig::default()
        };
        let (q_ref, m_ref) =
            QuantizedDataset::from_block(rm_view, &kinds, &bcfg, &det, &p_1t).unwrap();
        for pool in [&p_nat4, &p_ray4, &p_ray16] {
            let (q, m) = QuantizedDataset::from_block(rm_view, &kinds, &bcfg, &det, pool).unwrap();
            assert_eq!(m, m_ref);
            assert_eq!(q.n_rows(), q_ref.n_rows());
            assert_eq!(q.n_features(), q_ref.n_features());
            for f in 0..n_cols {
                assert_eq!(q.column_meta(f), q_ref.column_meta(f));
            }
        }
    }
}
