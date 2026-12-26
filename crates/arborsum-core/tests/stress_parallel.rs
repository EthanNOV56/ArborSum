//! Native multi-threaded stress tests for `arborsum_core::parallel::ThreadPool`.

#![forbid(unsafe_code)]

use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::panic::AssertUnwindSafe;
use std::thread;
use std::time::Duration;

use arborsum_core::parallel::{CachePadded, ThreadPool};
use arborsum_core::rng::SplitMix64;

#[test]
fn ten_thousand_rapid_epochs_across_mixed_schedules() {
    let pool = ThreadPool::new(8).expect("8-thread pool must succeed");
    let mut cumulative_checksum = 0u64;

    for epoch in 0..10_000usize {
        let len = 64 + (epoch % 193);
        let expected_sum: u64 = ((len as u64) * ((len as u64) - 1)) / 2;

        match epoch % 3 {
            0 => {
                let sum = AtomicU64::new(0);
                let min_grain = 1 + (epoch % 8);
                pool.for_each_range(len, min_grain, |range| {
                    let partial: u64 = range.map(|i| i as u64).sum();
                    sum.fetch_add(partial, Ordering::Relaxed);
                });
                let got = sum.load(Ordering::Relaxed);
                assert_eq!(got, expected_sum, "static mismatch at epoch {epoch}");
                cumulative_checksum = cumulative_checksum.wrapping_add(got);
            }
            1 => {
                let sum = AtomicU64::new(0);
                let chunk_size = 1 + (epoch % 11);
                pool.for_each_dynamic(len, chunk_size, |tid, range| {
                    assert!(tid < 8);
                    let partial: u64 = range.map(|i| i as u64).sum();
                    sum.fetch_add(partial, Ordering::Relaxed);
                });
                let got = sum.load(Ordering::Relaxed);
                assert_eq!(got, expected_sum, "dynamic mismatch at epoch {epoch}");
                cumulative_checksum = cumulative_checksum.wrapping_add(got);
            }
            _ => {
                let mask = AtomicUsize::new(0);
                let sum = AtomicU64::new(0);
                pool.broadcast(|tid, num_threads| {
                    assert_eq!(num_threads, 8);
                    mask.fetch_or(1usize << tid, Ordering::Relaxed);
                    sum.fetch_add((tid as u64) + 1, Ordering::Relaxed);
                });
                assert_eq!(mask.load(Ordering::Relaxed), (1usize << 8) - 1);
                let got = sum.load(Ordering::Relaxed);
                assert_eq!(got, 36, "broadcast mismatch at epoch {epoch}");
                cumulative_checksum = cumulative_checksum.wrapping_add(got);
            }
        }
    }

    assert!(cumulative_checksum > 0);
}

#[test]
fn spin_park_transition_jitter_stress() {
    let pool = ThreadPool::with_spin_iters(8, 16).expect("8-thread pool with spin=16 must succeed");
    let mut rng = SplitMix64::new(0xA5B0_5017_0001_2026);
    let per_thread_work: [CachePadded<AtomicU64>; 8] =
        core::array::from_fn(|_| CachePadded::new(AtomicU64::new(0)));

    for round in 0..300usize {
        // Pseudo-random idle delay in 0..=200 us to straddle the worker spin-to-park boundary.
        let idle_us = rng.next_u64() % 201;
        if idle_us > 0 {
            thread::sleep(Duration::from_micros(idle_us));
        }

        // Execute a short burst of back-to-back epochs after each idle gap.
        let burst_len = 2 + (round % 4);
        for burst in 0..burst_len {
            let len = 128usize;
            let expected: u64 = (0..len as u64).sum();
            let sum = AtomicU64::new(0);
            let slow_tid = (round + burst) % 8;

            if burst.is_multiple_of(2) {
                pool.for_each_dynamic(len, 4, |tid, range| {
                    if tid == slow_tid {
                        thread::yield_now();
                    }
                    let partial: u64 = range.map(|i| i as u64).sum();
                    per_thread_work[tid].fetch_add(1, Ordering::Relaxed);
                    sum.fetch_add(partial, Ordering::Relaxed);
                });
            } else {
                pool.for_each_range(len, 8, |range| {
                    if range.start == 0 {
                        thread::yield_now();
                    }
                    let partial: u64 = range.map(|i| i as u64).sum();
                    sum.fetch_add(partial, Ordering::Relaxed);
                });
            }

            assert_eq!(
                sum.load(Ordering::Relaxed),
                expected,
                "jitter mismatch at round {round}, burst {burst}"
            );
        }
    }

    let total_chunks: u64 = per_thread_work
        .iter()
        .map(|slot| slot.load(Ordering::Relaxed))
        .sum();
    assert!(total_chunks > 0);
}

#[test]
fn repeated_multi_worker_panic_recovery_stress() {
    let pool = ThreadPool::new(8).expect("8-thread pool must succeed");

    for round in 0..50usize {
        let surviving_sum = AtomicU64::new(0);
        let caller_panics = round.is_multiple_of(2);

        let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let stack_buf: [u64; 32] = core::array::from_fn(|i| (i as u64) + (round as u64));
            pool.broadcast(|tid, n| {
                assert_eq!(n, 8);
                if caller_panics && tid == 0 {
                    panic!("round-{round}-caller");
                }
                if tid == (round % 7) + 1 || tid == ((round + 3) % 7) + 1 {
                    panic!("round-{round}-worker-{tid}");
                }
                // Non-panicking threads yield briefly and read stack-borrowed data.
                thread::yield_now();
                let s: u64 = stack_buf.iter().sum();
                surviving_sum.fetch_add(s, Ordering::Relaxed);
            });
        }));

        assert!(res.is_err(), "round {round} must unwind panic to caller");
        assert!(
            surviving_sum.load(Ordering::Relaxed) > 0,
            "surviving threads must complete stack reads before unwind"
        );
    }

    // Verify persistent pool executes normal parallel reductions cleanly afterwards.
    let static_sum = AtomicU64::new(0);
    pool.for_each_range(1024, 16, |range| {
        static_sum.fetch_add(range.map(|i| i as u64).sum::<u64>(), Ordering::Relaxed);
    });
    assert_eq!(static_sum.load(Ordering::Relaxed), (0..1024u64).sum());

    let dynamic_sum = AtomicU64::new(0);
    pool.for_each_dynamic(1024, 13, |tid, range| {
        assert!(tid < 8);
        dynamic_sum.fetch_add(range.map(|i| i as u64).sum::<u64>(), Ordering::Relaxed);
    });
    assert_eq!(dynamic_sum.load(Ordering::Relaxed), (0..1024u64).sum());

    let mask = AtomicUsize::new(0);
    pool.broadcast(|tid, n| {
        assert_eq!(n, 8);
        mask.fetch_or(1usize << tid, Ordering::Relaxed);
    });
    assert_eq!(mask.load(Ordering::Relaxed), (1usize << 8) - 1);
}

#[test]
fn oversubscribed_barrier_preemption_torture() {
    // Force `T > physical_cores` oversubscription (`36` threads) so OS scheduler preemption and
    // runqueue sharing occur on every barrier; verifies the multi-phase spin -> yield -> park
    // backoff completes rapidly without convoy starvation, lost wakeups, or deadlocks.
    const THREADS: usize = 36;
    let pool = ThreadPool::new(THREADS).expect("36-thread oversubscribed pool must succeed");

    for epoch in 0..400usize {
        match epoch % 4 {
            0 => {
                let len = 256 + (epoch % 97);
                let expected: u64 = ((len as u64) * ((len as u64) - 1)) / 2;
                let sum = AtomicU64::new(0);
                pool.for_each_range(len, 2, |range| {
                    let partial: u64 = range.map(|i| i as u64).sum();
                    sum.fetch_add(partial, Ordering::Relaxed);
                });
                assert_eq!(
                    sum.load(Ordering::Relaxed),
                    expected,
                    "oversubscribed static mismatch at epoch {epoch}"
                );
            }
            1 => {
                let len = 300usize;
                let expected: u64 = ((len as u64) * ((len as u64) - 1)) / 2;
                let sum = AtomicU64::new(0);
                pool.for_each_dynamic(len, 3, |tid, range| {
                    assert!(tid < THREADS);
                    if (tid + epoch).is_multiple_of(11) {
                        thread::yield_now();
                    }
                    let partial: u64 = range.map(|i| i as u64).sum();
                    sum.fetch_add(partial, Ordering::Relaxed);
                });
                assert_eq!(
                    sum.load(Ordering::Relaxed),
                    expected,
                    "oversubscribed dynamic mismatch at epoch {epoch}"
                );
            }
            2 => {
                // Subset dispatch (`1..=THREADS`) leaving remaining oversubscribed workers idle/parked.
                let active = 2 + (epoch % (THREADS - 1));
                let mask = AtomicU64::new(0);
                pool.broadcast_up_to(active, |tid, n| {
                    assert_eq!(n, active);
                    assert!(tid < active);
                    mask.fetch_or(1u64 << tid, Ordering::Relaxed);
                });
                assert_eq!(
                    mask.load(Ordering::Relaxed),
                    (1u64 << active) - 1,
                    "oversubscribed subset broadcast mismatch at epoch {epoch}"
                );
            }
            _ => {
                let mask = AtomicU64::new(0);
                pool.broadcast(|tid, n| {
                    assert_eq!(n, THREADS);
                    mask.fetch_or(1u64 << tid, Ordering::Relaxed);
                });
                assert_eq!(
                    mask.load(Ordering::Relaxed),
                    (1u64 << THREADS) - 1,
                    "oversubscribed full broadcast mismatch at epoch {epoch}"
                );
            }
        }
    }
}

#[test]
fn asymmetric_straggler_and_caller_preemption_stress() {
    // Exercises multi-straggler epochs where both caller (`tid == 0`) and multiple workers
    // experience simulated preemption / hybrid frequency skew across spin, yield, and park phases.
    const THREADS: usize = 14;
    let pool = ThreadPool::new(THREADS).expect("14-thread pool must succeed");
    let mut rng = SplitMix64::new(0x00E8_2048_5EED_2026);

    for round in 0..250usize {
        if round.is_multiple_of(25) {
            // Force occasional full worker park transitions between bursts.
            thread::sleep(Duration::from_micros(180 + (rng.next_u64() % 120)));
        }
        let straggler_a = (rng.next_u64() as usize) % THREADS;
        let straggler_b = (rng.next_u64() as usize) % THREADS;
        let delay_us = rng.next_u64() % 80;

        let mask = AtomicU64::new(0);
        let sum = AtomicU64::new(0);
        pool.broadcast(|tid, n| {
            assert_eq!(n, THREADS);
            if tid == straggler_a || tid == straggler_b {
                if delay_us > 40 {
                    thread::sleep(Duration::from_micros(delay_us - 40));
                } else {
                    for _ in 0..4 {
                        thread::yield_now();
                    }
                }
            }
            mask.fetch_or(1u64 << tid, Ordering::Relaxed);
            sum.fetch_add((tid as u64) + 1, Ordering::Relaxed);
        });
        assert_eq!(mask.load(Ordering::Relaxed), (1u64 << THREADS) - 1);
        assert_eq!(
            sum.load(Ordering::Relaxed),
            ((THREADS * (THREADS + 1)) / 2) as u64
        );
    }
}
