//! Integration tests for `arborsum-bench bench-rivals-ext`:
//! portable binary/data-dir discovery precedence, strict non-clamping validation,
//! mock-driver roundtrip across all three suites (`inference`, `real`, `scale`),
//! JSON/Markdown serialization, and OSS hygiene checks.

#![forbid(unsafe_code)]

use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use arborsum_bench::rivals_bench::{RuntimeDiscoverySource, resolve_runtime_binary_with};
use arborsum_bench::rivals_ext_bench::{
    RivalsExtBenchConfig, RivalsExtBenchReport, RivalsExtScale, RivalsExtSuite,
    render_rivals_ext_bench_markdown, resolve_data_dir_with, run_rivals_ext_bench_with_env,
};
use arborsum_core::ArborError;

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        let id = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("{prefix}_{}_{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_executable_script(dir: &Path, name: &str, body: &str) -> PathBuf {
    let p = dir.join(name);
    fs::write(&p, body).expect("write script");
    #[cfg(unix)]
    {
        let mut perms = fs::metadata(&p).expect("stat script").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&p, perms).expect("chmod script");
    }
    p
}

#[test]
fn bench_rivals_ext_discovery_validation_and_mock_driver_roundtrip() {
    let tmp = TempDirGuard::new("bench_rivals_ext_mock");

    // 1. Discovery precedence for both `--python-bin` and `--data-dir`.
    let cli_py = tmp.path().join("cli_py");
    let env_py = tmp.path().join("env_py");
    let path_dir = tmp.path().join("bin_dir");
    fs::create_dir_all(&path_dir).expect("create bin_dir");
    let path_py = path_dir.join("python3");
    fs::write(&cli_py, "").expect("write cli_py");
    fs::write(&env_py, "").expect("write env_py");
    fs::write(&path_py, "").expect("write path_py");

    let (p1, s1) = resolve_runtime_binary_with(
        Some(&cli_py),
        Some(env_py.as_os_str()),
        Some(path_dir.as_os_str()),
        "python3",
    );
    assert_eq!(p1.as_deref(), Some(cli_py.as_path()));
    assert_eq!(s1, RuntimeDiscoverySource::CliFlag);

    let (p2, s2) = resolve_runtime_binary_with(
        None,
        Some(env_py.as_os_str()),
        Some(path_dir.as_os_str()),
        "python3",
    );
    assert_eq!(p2.as_deref(), Some(env_py.as_path()));
    assert_eq!(s2, RuntimeDiscoverySource::EnvVar);

    let (p3, s3) = resolve_runtime_binary_with(None, None, Some(path_dir.as_os_str()), "python3");
    assert_eq!(p3.as_deref(), Some(path_py.as_path()));
    assert_eq!(s3, RuntimeDiscoverySource::PathSearch);

    let cli_data = tmp.path().join("cli_data");
    let env_data = tmp.path().join("env_data");
    let (d1, ds1) = resolve_data_dir_with(Some(&cli_data), Some(env_data.as_os_str()));
    assert_eq!(d1.as_deref(), Some(cli_data.as_path()));
    assert_eq!(ds1, RuntimeDiscoverySource::CliFlag);

    let (d2, ds2) = resolve_data_dir_with(None, Some(env_data.as_os_str()));
    assert_eq!(d2.as_deref(), Some(env_data.as_path()));
    assert_eq!(ds2, RuntimeDiscoverySource::EnvVar);

    let (d3, ds3) = resolve_data_dir_with(None, None);
    assert!(d3.is_none());
    assert_eq!(ds3, RuntimeDiscoverySource::NotFound);

    // 2. Strict non-clamping validation & missing interpreter rejection.
    let bad_threads = RivalsExtBenchConfig {
        threads: Some(0),
        smoke: true,
        ..RivalsExtBenchConfig::default()
    };
    assert!(matches!(
        run_rivals_ext_bench_with_env(&bad_threads, None, None, None),
        Err(ArborError::InvalidConfig {
            field: "num_threads",
            ..
        })
    ));

    let bad_repeats = RivalsExtBenchConfig {
        repeats: Some(0),
        smoke: true,
        ..RivalsExtBenchConfig::default()
    };
    assert!(matches!(
        run_rivals_ext_bench_with_env(&bad_repeats, None, None, None),
        Err(ArborError::InvalidConfig {
            field: "repeats",
            ..
        })
    ));

    let missing_py = RivalsExtBenchConfig {
        threads: Some(2),
        repeats: Some(1),
        smoke: true,
        ..RivalsExtBenchConfig::default()
    };
    assert!(matches!(
        run_rivals_ext_bench_with_env(&missing_py, None, None, None),
        Err(ArborError::InvalidConfig {
            field: "python_bin",
            ..
        })
    ));

    // 3. End-to-end mock-driver roundtrip across Scale suite (verifies det vs nondet ratio,
    //    JSON roundtrip, and GFM Markdown rendering without external Python ML wheels).
    #[cfg(unix)]
    let mock_py = write_executable_script(
        tmp.path(),
        "mock_python.sh",
        r#"#!/usr/bin/env bash
set -euo pipefail
RESP="$3"
cat > "$RESP" <<'EOF'
{
  "versions": {"python": "3.12-mock", "onnxruntime": "mock", "lleaves": "mock"},
  "inference": null,
  "real": {"california": null, "covtype": null, "unavailable": ["offline-mock"]},
  "scale": {"entries": []}
}
EOF
"#,
    );
    #[cfg(windows)]
    let mock_py = write_executable_script(
        tmp.path(),
        "mock_python.cmd",
        "@echo off\r\n(\r\necho {\r\necho   \"versions\": {\"python\": \"3.12-mock\", \"onnxruntime\": \"mock\", \"lleaves\": \"mock\"},\r\necho   \"inference\": null,\r\necho   \"real\": {\"california\": null, \"covtype\": null, \"unavailable\": [\"offline-mock\"]},\r\necho   \"scale\": {\"entries\": []}\r\necho }\r\n) > \"%~3\"\r\n",
    );
    let dummy_driver = tmp.path().join("dummy_ext_driver.py");
    fs::write(&dummy_driver, "# mock\n").expect("write dummy driver");

    let cfg = RivalsExtBenchConfig {
        suite: RivalsExtSuite::Scale,
        scale: RivalsExtScale::Smoke,
        threads: Some(2),
        repeats: Some(1),
        smoke: true,
        python_bin: Some(mock_py),
        data_dir: Some(cli_data),
        driver_script: Some(dummy_driver),
        isolate_arborsum_scale_rss: false,
        ..RivalsExtBenchConfig::default()
    };
    let report =
        run_rivals_ext_bench_with_env(&cfg, None, None, None).expect("mock rivals ext run");
    assert_eq!(report.suite, "scale");
    assert_eq!(report.scale, "smoke");
    assert_eq!(report.effective_threads, 2);
    assert_eq!(report.python_discovery, RuntimeDiscoverySource::CliFlag);
    assert_eq!(report.data_dir_discovery, RuntimeDiscoverySource::CliFlag);
    // 2 shapes x 2 objectives x 2 determinism modes = 8 ArborSum entries, 4 det/nondet ratios.
    assert_eq!(report.scale_gbdt.len(), 8);
    assert_eq!(report.scale_det_ratios.len(), 4);
    assert!(
        report
            .scale_gbdt
            .iter()
            .all(|e| e.engine == "arborsum-det" || e.engine == "arborsum-nondet")
    );
    assert!(
        report
            .scale_det_ratios
            .iter()
            .all(|r| r.train_1t_det_over_nondet > 0.0 && r.train_nt_det_over_nondet > 0.0)
    );

    let json = serde_json::to_string(&report).expect("serialize ext rivals json");
    let parsed: RivalsExtBenchReport =
        serde_json::from_str(&json).expect("deserialize ext rivals json");
    assert_eq!(parsed.arborsum_version, report.arborsum_version);
    assert_eq!(parsed.scale_gbdt.len(), report.scale_gbdt.len());
    assert_eq!(parsed.scale_det_ratios.len(), report.scale_det_ratios.len());

    let md = render_rivals_ext_bench_markdown(&report);
    assert!(md.contains("# ArborSum Extended Rival Benchmark Report"));
    assert!(md.contains("## Suite 3: Large-Scale Synthetic GBDT Scaling"));
    assert!(md.contains("### Suite 3 Determinism Overhead"));
    assert!(md.contains("`arborsum-det`"));
    assert!(md.contains("`arborsum-nondet`"));
}

#[test]
fn bench_rivals_ext_oss_hygiene_no_hardcoded_local_paths() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let files = [
        manifest_dir.join("src").join("rivals_ext_bench.rs"),
        manifest_dir.join("tools").join("rival_ext_driver.py"),
    ];
    for file in files {
        let content = fs::read_to_string(&file).expect("read tracked bench file");
        assert!(
            !content.contains("/home/"),
            "hardcoded /home/ path found in {}",
            file.display()
        );
        assert!(
            !content.contains("/tmp/arborsum-rival"),
            "hardcoded /tmp/arborsum-rival path found in {}",
            file.display()
        );
    }
}
