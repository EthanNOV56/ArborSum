//! Focused integration tests for `arborsum-bench bench-r-rivals`:
//! portable `Rscript` & `R_LIBS_USER` discovery precedence, strict config validation,
//! mock `Rscript` child-process environment propagation, and end-to-end CLI/JSON/Markdown
//! round-trip without requiring external R packages in unit tests.

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use arborsum::prelude::ArborError;
use arborsum_bench::r_rivals_bench::{
    RRivalsBenchConfig, resolve_r_libs_dir_with, run_r_rivals_bench_with_env,
};
#[cfg(unix)]
use arborsum_bench::r_rivals_bench::{
    RRivalsBenchReport, RRivalsScale, RRivalsSuite, render_r_rivals_bench_markdown,
};
use arborsum_bench::rivals_bench::{RuntimeDiscoverySource, resolve_runtime_binary_with};

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = env::temp_dir().join(format!(
            "arborsum_r_rivals_test_{tag}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create test temp dir");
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

#[cfg(unix)]
fn write_executable_script(dir: &Path, name: &str, body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;

    let path = dir.join(name);
    fs::write(&path, body).expect("write executable script");
    let mut perms = fs::metadata(&path).expect("stat script").permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&path, perms).expect("chmod +x script");
    path
}

#[test]
fn bench_r_rivals_discovery_precedence_and_validation() {
    let tmp = TempDirGuard::new("discovery");

    // 1. Rscript discovery precedence: CLI flag > env var > PATH > NotFound.
    let cli_bin = tmp.path().join("cli_rscript");
    let env_bin = tmp.path().join("env_rscript");
    let path_dir = tmp.path().join("bin_dir");
    fs::create_dir_all(&path_dir).expect("create bin_dir");
    let path_bin = path_dir.join("Rscript");
    fs::write(&cli_bin, "").expect("write cli_rscript");
    fs::write(&env_bin, "").expect("write env_rscript");
    fs::write(&path_bin, "").expect("write path Rscript");

    let (p1, s1) = resolve_runtime_binary_with(
        Some(&cli_bin),
        Some(env_bin.as_os_str()),
        Some(path_dir.as_os_str()),
        "Rscript",
    );
    assert_eq!(p1.as_deref(), Some(cli_bin.as_path()));
    assert_eq!(s1, RuntimeDiscoverySource::CliFlag);

    let (p2, s2) = resolve_runtime_binary_with(
        None,
        Some(env_bin.as_os_str()),
        Some(path_dir.as_os_str()),
        "Rscript",
    );
    assert_eq!(p2.as_deref(), Some(env_bin.as_path()));
    assert_eq!(s2, RuntimeDiscoverySource::EnvVar);

    let (p3, s3) = resolve_runtime_binary_with(None, None, Some(path_dir.as_os_str()), "Rscript");
    assert_eq!(p3.as_deref(), Some(path_bin.as_path()));
    assert_eq!(s3, RuntimeDiscoverySource::PathSearch);

    let (p4, s4) = resolve_runtime_binary_with(None, None, None, "Rscript");
    assert!(p4.is_none());
    assert_eq!(s4, RuntimeDiscoverySource::NotFound);

    // 2. R library directory precedence: --r-libs-dir > ARBORSUM_BENCH_R_LIBS > NotFound.
    let cli_libs = tmp.path().join("cli_rlibs");
    let env_libs = tmp.path().join("env_rlibs");
    let (l1, ls1) = resolve_r_libs_dir_with(Some(&cli_libs), Some(env_libs.as_os_str()));
    assert_eq!(l1.as_deref(), Some(cli_libs.as_path()));
    assert_eq!(ls1, RuntimeDiscoverySource::CliFlag);

    let (l2, ls2) = resolve_r_libs_dir_with(None, Some(env_libs.as_os_str()));
    assert_eq!(l2.as_deref(), Some(env_libs.as_path()));
    assert_eq!(ls2, RuntimeDiscoverySource::EnvVar);

    let (l3, ls3) = resolve_r_libs_dir_with(None, Some(std::ffi::OsStr::new("   ")));
    assert!(l3.is_none());
    assert_eq!(ls3, RuntimeDiscoverySource::NotFound);

    // 3. Strict non-clamping validation & missing Rscript rejection.
    let bad_threads = RRivalsBenchConfig {
        threads: Some(0),
        smoke: true,
        ..RRivalsBenchConfig::default()
    };
    assert!(matches!(
        run_r_rivals_bench_with_env(&bad_threads, None, None, None),
        Err(ArborError::InvalidConfig {
            field: "num_threads",
            ..
        })
    ));

    let bad_repeats = RRivalsBenchConfig {
        repeats: Some(0),
        smoke: true,
        ..RRivalsBenchConfig::default()
    };
    assert!(matches!(
        run_r_rivals_bench_with_env(&bad_repeats, None, None, None),
        Err(ArborError::InvalidConfig {
            field: "repeats",
            ..
        })
    ));

    let missing_r = RRivalsBenchConfig {
        smoke: true,
        threads: Some(2),
        repeats: Some(1),
        ..RRivalsBenchConfig::default()
    };
    assert!(matches!(
        run_r_rivals_bench_with_env(&missing_r, None, None, None),
        Err(ArborError::InvalidConfig {
            field: "rscript_bin",
            ..
        })
    ));
}

#[cfg(unix)]
#[test]
fn bench_r_rivals_mock_rscript_env_propagation_and_cli_roundtrip() {
    let tmp = TempDirGuard::new("mock_roundtrip");
    let fake_rlibs = tmp.path().join("isolated_rlibs");
    fs::create_dir_all(&fake_rlibs).expect("create isolated_rlibs");
    let seen_rlibs_file = tmp.path().join("seen_r_libs_user.txt");

    // Mock Rscript verifies R_LIBS_USER propagation and returns a valid minimal JSON response.
    let mock_rscript = write_executable_script(
        tmp.path(),
        "mock_rscript.sh",
        &format!(
            r#"#!/usr/bin/env bash
set -euo pipefail
printf '%s' "${{R_LIBS_USER:-}}" > "{}"
RESP="$3"
cat > "$RESP" <<'EOF'
{{
  "versions": {{"R": "4.5-mock", "ranger": "mock", "grf": "mock"}},
  "ranger": {{"entries": []}}
}}
EOF
"#,
            seen_rlibs_file.display()
        ),
    );
    let dummy_driver = tmp.path().join("dummy_driver.R");
    fs::write(&dummy_driver, "# mock R driver\n").expect("write dummy driver");

    // 1. Direct API round-trip with --suite grf (ArborSum Honest + SparseKernelWeights evaluated).
    let cfg_grf = RRivalsBenchConfig {
        suite: RRivalsSuite::Grf,
        scale: RRivalsScale::Smoke,
        threads: Some(2),
        repeats: Some(1),
        smoke: true,
        rscript_bin: Some(mock_rscript.clone()),
        r_libs_dir: Some(fake_rlibs.clone()),
        driver_script: Some(dummy_driver.clone()),
        ..RRivalsBenchConfig::default()
    };
    let report_grf = run_r_rivals_bench_with_env(&cfg_grf, None, None, None).expect("mock grf run");
    assert_eq!(report_grf.suite, "grf");
    assert_eq!(report_grf.scale, "smoke");
    assert!(report_grf.smoke);
    assert_eq!(report_grf.effective_threads, 2);
    assert_eq!(
        report_grf.rscript_discovery,
        RuntimeDiscoverySource::CliFlag
    );
    assert_eq!(report_grf.r_libs_discovery, RuntimeDiscoverySource::CliFlag);
    assert!(report_grf.ranger.is_empty());
    assert_eq!(report_grf.grf_honest.len(), 2);
    assert_eq!(report_grf.grf_kernel_weights.len(), 2);
    for kw in &report_grf.grf_kernel_weights {
        assert_eq!(kw.zero_ulp_1t_vs_nt, Some(true));
        assert!(kw.max_row_sum_err < 1e-12);
        assert!(kw.weight_pred_max_diff < 1e-10);
        assert!(kw.nnz > 0);
        assert!(kw.csr_payload_bytes > 0);
        assert!(kw.aux_bytes > 0);
    }

    let seen_rlibs = fs::read_to_string(&seen_rlibs_file).expect("read seen_r_libs_user");
    assert!(
        seen_rlibs.starts_with(fake_rlibs.to_str().expect("utf8 path")),
        "expected R_LIBS_USER to start with '{}', got '{seen_rlibs}'",
        fake_rlibs.display()
    );

    // 2. End-to-end compiled CLI round-trip (`arborsum-bench bench-r-rivals --suite ranger --smoke`).
    let json_path = tmp.path().join("r_rivals.json");
    let md_path = tmp.path().join("r_rivals.md");
    let output = Command::new(env!("CARGO_BIN_EXE_arborsum-bench"))
        .args([
            "bench-r-rivals",
            "--suite",
            "ranger",
            "--smoke",
            "--threads",
            "2",
            "--repeats",
            "1",
            "--rscript-bin",
            mock_rscript.to_str().expect("utf8 rscript"),
            "--r-libs-dir",
            fake_rlibs.to_str().expect("utf8 rlibs"),
            "--driver-script",
            dummy_driver.to_str().expect("utf8 driver"),
            "--json-out",
            json_path.to_str().expect("utf8 json"),
            "--md-out",
            md_path.to_str().expect("utf8 md"),
        ])
        .output()
        .expect("spawn arborsum-bench bench-r-rivals");

    assert!(
        output.status.success(),
        "bench-r-rivals CLI failed: status={}, stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    let json_text = fs::read_to_string(&json_path).expect("read r_rivals json");
    let report: RRivalsBenchReport = serde_json::from_str(&json_text).expect("parse r_rivals json");
    assert_eq!(report.arborsum_version, arborsum::VERSION);
    assert_eq!(report.suite, "ranger");
    assert_eq!(report.scale, "smoke");
    // 2 smoke dataset tiers x 8 ArborSum entries (rf-reg hist/exact, rf-clf hist/exact, et-reg hist/exact, et-clf hist/exact) = 16
    assert_eq!(report.ranger.len(), 16);
    assert!(report.grf_honest.is_empty());
    assert!(report.grf_kernel_weights.is_empty());
    for e in &report.ranger {
        assert!(e.test_metric.is_finite());
        assert!(e.oob_metric.is_finite());
        assert!(e.oob_valid_rows > 0);
    }

    let md_text = fs::read_to_string(&md_path).expect("read r_rivals md");
    assert_eq!(md_text, render_r_rivals_bench_markdown(&report));
    assert!(md_text.contains(
        "# ArborSum R Forest (Random Forest, ExtraTrees & Honest Forest) Rival Benchmark Report"
    ));
    assert!(md_text.contains("## Suite 1: ArborSum (`Hist` & `Exact`) vs R `ranger`"));
}
