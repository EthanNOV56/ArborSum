//! Exercise the process-wide thread budget without changing the test runner's environment.
#![cfg(not(miri))]
#![forbid(unsafe_code)]

use arborsum_core::{ArborError, CpuTopology, ParallelismConfig, ThreadPool};
use std::process::Command;

#[test]
fn automatic_pool_obeys_environment_and_explicit_overrides() {
    if let Ok(input) = std::env::var("ARBORSUM_TEST_THREAD_BUDGET") {
        let auto = ThreadPool::from_config(&ParallelismConfig::new());
        match input.as_str() {
            "1" => assert_eq!(auto.unwrap().num_threads(), 1),
            "invalid" => assert!(matches!(
                auto,
                Err(ArborError::InvalidConfig {
                    field: "RAYON_NUM_THREADS",
                    ..
                })
            )),
            _ => assert_eq!(
                auto.unwrap().num_threads(),
                CpuTopology::detect().default_num_threads()
            ),
        }
        let explicit = ThreadPool::from_config(&ParallelismConfig::new().with_threads(2)).unwrap();
        assert_eq!(explicit.num_threads(), 2);
        explicit.broadcast(|_, _| {
            let nested = ThreadPool::from_config(&ParallelismConfig::new()).unwrap();
            assert_eq!(nested.num_threads(), 1);
        });
        return;
    }
    for input in ["1", "0", "999999", "invalid"] {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "automatic_pool_obeys_environment_and_explicit_overrides",
            ])
            .env("ARBORSUM_TEST_THREAD_BUDGET", input)
            .env("RAYON_NUM_THREADS", input)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "thread budget {input}: {}",
            String::from_utf8_lossy(&output.stdout)
        );
    }
}
