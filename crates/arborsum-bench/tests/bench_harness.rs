//! Comprehensive unit and integration tests for `arborsum-bench`.

#![forbid(unsafe_code)]

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use arborsum_bench::csv_io::{
    parse_dataset_csv, parse_predictions, write_dataset_csv, write_dataset_csv_file,
};
use arborsum_bench::m1_bench::{
    LeafSchedule, M1_MED_LEAF_ROWS, M1_SMALL_LEAF_ROWS, M1BenchConfig, M1BenchReport, M1Suite,
    compute_leaf_reference_checksum, render_m1_bench_markdown, run_m1_bench,
};
use arborsum_bench::m2_bench::{
    M2BackendMode, M2BenchConfig, M2BenchReport, M2DeterminismMode, M2Scale, M2Suite,
    render_m2_bench_markdown, run_m2_bench,
};
#[cfg(unix)]
use arborsum_bench::m3_bench::M3OracleEngine;
use arborsum_bench::m3_bench::{
    M3_NUMERICAL_WORKLOADS, M3BackendMode, M3BenchConfig, M3BenchReport, M3OracleRunStatus,
    M3Scale, M3Suite, render_m3_bench_markdown, run_m3_bench_with_env, run_m3_perf_worker,
};
use arborsum_bench::m4_bench::{
    M4BackendMode, M4BenchConfig, M4BenchReport, M4OracleEngine, M4OracleRunStatus,
    M4OracleWorkload, M4Scale, M4Suite, run_m4_bench_with_env,
};
#[cfg(unix)]
use arborsum_bench::m4_bench::{render_m4_bench_markdown, run_m4_perf_worker};
use arborsum_bench::m5_bench::{
    M5_MONOTONE_CHECK_PAIRS, M5BenchConfig, M5BenchReport, M5Engine, M5RunStatus, M5Scale, M5Suite,
    run_m5_bench_with_env,
};
#[cfg(unix)]
use arborsum_bench::m5_bench::{render_m5_bench_markdown, run_m5_perf_worker};
use arborsum_bench::m6_bench::{
    M6_LGB_PARITY_TOL, M6_XGB_F32_PARITY_TOL, M6_XGB_F64_ROUNDTRIP_TOL, M6BenchConfig,
    M6BenchReport, M6LiveInteropStatus, M6Scale, M6Suite, M6TrainEngine, M6TrainRunStatus,
    run_m6_bench_with_env,
};
#[cfg(unix)]
use arborsum_bench::m6_bench::{render_m6_bench_markdown, run_m6_perf_worker};
use arborsum_bench::m7_bench::{
    M7_EFFICIENCY_TOL, M7_LINEAR_PD_PARITY_TOL, M7_SHAP_DEPTHS, M7BenchConfig, M7BenchReport,
    M7Scale, M7Suite, render_m7_bench_markdown, run_m7_bench, run_m7_perf_worker,
};
use arborsum_bench::oracle::{
    DEFAULT_LIGHTGBM_EXE, DEFAULT_XGBOOST_EXE, ENV_LIGHTGBM_BIN, ENV_XGBOOST_BIN,
    OracleCompareConfig, OracleCompareReport, OracleDiscoverySource, OracleRunStatus,
    categorical_feature_indices, resolve_oracle_binary_with, run_oracle_compare_with_env,
};
#[cfg(unix)]
use arborsum_bench::oracle::{GroundTruthEval, OracleEngine};
use arborsum_bench::parity::{
    compute_midranks, compute_parity, eval_binary_metrics, eval_regression_metrics,
    eval_regression_rmse,
};
use arborsum_bench::perf::{
    CommandRunOptions, PerfAvailability, build_command_plan, classify_perf_probe_output,
    parse_perf_stat_csv, parse_vm_hwm_kb, validate_cpu_list,
};
use arborsum_bench::report::{
    render_generate_markdown, render_oracle_compare_markdown, run_generate, write_json_file,
    write_text_file,
};
use arborsum_bench::rivals_bench::{
    RivalsBenchConfig, RivalsBenchReport, RivalsScale, RivalsSuite, RuntimeDiscoverySource,
    render_rivals_bench_markdown, resolve_runtime_binary_with, run_rivals_bench_with_env,
};
use arborsum_bench::v02_bench::{
    V02_KERNEL_WEIGHT_SUM_TOL, V02_MICRO_BATCH_SIZES, V02_SHAP_EFFICIENCY_TOL,
    V02_SHAP_SYMMETRY_TOL, V02BenchConfig, V02BenchReport, V02Scale, V02Suite,
    render_v02_bench_markdown, run_v02_bench,
};
use arborsum_core::{
    ArborError, DEFAULT_SPIN_ITERS, FeatureKind, MAX_POOL_THREADS, SyntheticDataset, SyntheticSpec,
    WorkloadKind, WorkloadScale, is_avx2_available,
};

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let id = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("arborsum_bench_test_{label}_{pid}_{id}"));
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

fn write_executable_script(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    fs::write(&path, body).expect("write mock executable script");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&path).expect("stat script").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod +x script");
    }
    path
}

#[test]
fn csv_roundtrip_preserves_nan_neg_zero_subnormals_and_large_floats() {
    let subnormal: f32 = 1.0e-40_f32;
    assert!(subnormal.is_subnormal());
    let large: f32 = 1.0e30_f32;

    let ds = SyntheticDataset {
        name: "edge-cases",
        kind: WorkloadKind::DenseRegression,
        n_rows: 2,
        n_cols: 5,
        feature_kinds: vec![FeatureKind::Numerical; 5],
        features: vec![
            f32::NAN,
            -0.0_f32,
            subnormal,
            large,
            -2.751_234_5_f32,
            0.0_f32,
            f32::MIN_POSITIVE,
            -1.0e-40_f32,
            42.0_f32,
            f32::NAN,
        ],
        targets: vec![-0.0_f32, 12.75_f32],
        weights: None,
    };

    let mut bytes = Vec::new();
    let written = write_dataset_csv(&ds, &mut bytes).expect("serialize csv");
    assert_eq!(written as usize, bytes.len());
    let text = String::from_utf8(bytes).expect("valid utf8 csv");

    // Verify `-0.0` was canonicalized to `0` (never `-0`) and `NaN` emitted verbatim.
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 2);
    assert!(lines[0].starts_with("0,NaN,0,"));
    assert!(!text.contains("-0,"));

    let parsed = parse_dataset_csv(&text).expect("parse csv roundtrip");
    assert_eq!(parsed.n_rows, 2);
    assert_eq!(parsed.n_cols, 5);
    assert_eq!(parsed.targets[0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(parsed.targets[1].to_bits(), 12.75_f32.to_bits());

    for (orig, rec) in ds.features.iter().zip(parsed.features.iter()) {
        if orig.is_nan() {
            assert!(rec.is_nan());
        } else if *orig == 0.0 {
            assert_eq!(rec.to_bits(), 0.0_f32.to_bits());
        } else {
            assert_eq!(orig.to_bits(), rec.to_bits());
        }
    }
}

#[test]
fn csv_writer_rejects_non_finite_targets_and_infinite_features() {
    let bad_feat = SyntheticDataset {
        name: "bad-inf",
        kind: WorkloadKind::DenseRegression,
        n_rows: 1,
        n_cols: 2,
        feature_kinds: vec![FeatureKind::Numerical; 2],
        features: vec![1.0, f32::INFINITY],
        targets: vec![0.5],
        weights: None,
    };
    let err = write_dataset_csv(&bad_feat, Vec::new()).expect_err("must reject +inf feature");
    assert!(matches!(err, ArborError::InvalidFloat { index: 1, .. }));

    let bad_target = SyntheticDataset {
        name: "bad-target",
        kind: WorkloadKind::DenseRegression,
        n_rows: 1,
        n_cols: 2,
        feature_kinds: vec![FeatureKind::Numerical; 2],
        features: vec![1.0, 2.0],
        targets: vec![f32::NAN],
        weights: None,
    };
    let err2 = write_dataset_csv(&bad_target, Vec::new()).expect_err("must reject NaN target");
    assert!(matches!(err2, ArborError::InvalidFloat { index: 0, .. }));
}

#[test]
fn parse_predictions_accepts_single_and_multiclass_and_canonicalizes_neg_zero() {
    let single = "0.25\n-0.0\n1.5e-4\n";
    let parsed = parse_predictions(single, 3, 1, true).expect("parse 1-col");
    assert_eq!(parsed.len(), 3);
    assert_eq!(parsed[0], 0.25);
    assert_eq!(parsed[1].to_bits(), 0.0_f64.to_bits());
    assert!((parsed[2] - 1.5e-4).abs() < 1e-15);

    let multi = "0.1\t0.2\t0.7\n0.8\t0.15\t0.05\n";
    let parsed_m = parse_predictions(multi, 2, 3, true).expect("parse 3-col");
    assert_eq!(parsed_m, vec![0.1, 0.2, 0.7, 0.8, 0.15, 0.05]);
}

#[test]
fn parse_predictions_rejects_malformed_truncated_wrong_cols_and_non_finite() {
    assert!(parse_predictions("", 1, 1, true).is_err());

    let trunc = parse_predictions("0.1\n0.2\n", 3, 1, true).expect_err("truncated rows");
    assert!(matches!(
        trunc,
        ArborError::ShapeMismatch {
            expected: 3,
            actual: 2,
            ..
        }
    ));

    let wrong_cols = parse_predictions("0.1\t0.2\n0.3\n", 2, 2, true).expect_err("wrong col count");
    assert!(wrong_cols.to_string().contains("row 1"));

    let extra_cols = parse_predictions("0.1\t0.2\t0.3\n", 1, 2, true).expect_err("extra col count");
    assert!(extra_cols.to_string().contains("row 0"));

    let bad_tok = parse_predictions("0.1\nnot_a_float\n", 2, 1, true).expect_err("malformed token");
    let msg = bad_tok.to_string();
    assert!(msg.contains("row 1") && msg.contains("col 0"));

    let nan_err =
        parse_predictions("0.1\t0.9\n0.4\tNaN\n", 2, 2, true).expect_err("reject NaN prediction");
    let nan_msg = nan_err.to_string();
    assert!(nan_msg.contains("row 1") && nan_msg.contains("col 1"));

    let inf_err = parse_predictions("-inf\n", 1, 1, true).expect_err("reject -inf prediction");
    assert!(inf_err.to_string().contains("row 0, col 0"));

    // Explicit opt-out (`reject_non_finite = false`) permits parsing NaN/inf.
    let allowed = parse_predictions("NaN\ninf\n", 2, 1, false).expect("allow non-finite");
    assert!(allowed[0].is_nan());
    assert!(allowed[1].is_infinite());
}

#[test]
fn compute_parity_identical_and_constant_vectors() {
    let xs = vec![-2.5, 0.0, 1.25, 4.75, 9.0];
    let p = compute_parity(&xs, &xs).expect("identical parity");
    assert_eq!(p.count, 5);
    assert_eq!(p.max_abs_diff, 0.0);
    assert_eq!(p.mean_abs_diff, 0.0);
    assert_eq!(p.rmse, 0.0);
    assert!((p.pearson_r - 1.0).abs() < 1e-12);
    assert!((p.spearman_rho - 1.0).abs() < 1e-12);

    // Identical constant vectors yield correlation 1.0; one constant / one varying yields 0.0.
    let c = vec![3.0; 4];
    let pc = compute_parity(&c, &c).expect("constant identical");
    assert_eq!(pc.pearson_r, 1.0);
    assert_eq!(pc.spearman_rho, 1.0);

    let v = vec![1.0, 2.0, 3.0, 4.0];
    let pcv = compute_parity(&c, &v).expect("constant vs varying");
    assert_eq!(pcv.pearson_r, 0.0);
    assert_eq!(pcv.spearman_rho, 0.0);
}

#[test]
fn compute_parity_affine_and_monotone_nonlinear_transforms() {
    let xs: Vec<f64> = (1..=8).map(|k| k as f64).collect();
    let affine: Vec<f64> = xs.iter().map(|&x| 3.0 * x - 7.0).collect();
    let pa = compute_parity(&xs, &affine).expect("affine parity");
    assert!((pa.pearson_r - 1.0).abs() < 1e-12);
    assert!((pa.spearman_rho - 1.0).abs() < 1e-12);
    assert!(pa.rmse > 0.0);
    assert_eq!(pa.max_abs_diff_index, 7);
    assert!((pa.max_abs_diff - 9.0).abs() < 1e-12);

    let nonlinear: Vec<f64> = xs.iter().map(|&x| x.powi(4) + (0.5 * x).exp()).collect();
    let pn = compute_parity(&xs, &nonlinear).expect("nonlinear monotone parity");
    assert!((pn.spearman_rho - 1.0).abs() < 1e-12);
    assert!(pn.pearson_r < 0.99);
}

#[test]
fn compute_parity_exact_tie_averaged_midranks() {
    // Values with ties: [10, 20, 20, 30, 30, 30] -> midranks [1.0, 2.5, 2.5, 5.0, 5.0, 5.0]
    let vals = vec![30.0, 10.0, 20.0, 30.0, 20.0, 30.0];
    let ranks = compute_midranks(&vals);
    assert_eq!(ranks, vec![5.0, 1.0, 2.5, 5.0, 2.5, 5.0]);

    // Compare `lhs = [1, 2, 2, 4]` (ranks [1, 2.5, 2.5, 4]) against
    // `rhs = [10, 30, 20, 40]` (ranks [1, 3, 2, 4]):
    // Mean of both rank vectors is 2.5.
    // dx = [-1.5, 0, 0, 1.5], dy = [-1.5, 0.5, -0.5, 1.5]
    // cov = 4.5, var_x = 4.5, var_y = 5.0 -> rho = 4.5 / sqrt(22.5) = sqrt(0.9)
    let lhs = vec![1.0, 2.0, 2.0, 4.0];
    let rhs = vec![10.0, 30.0, 20.0, 40.0];
    let p = compute_parity(&lhs, &rhs).expect("tied spearman");
    let expected_rho = 0.9_f64.sqrt();
    assert!((p.spearman_rho - expected_rho).abs() < 1e-12);
}

#[test]
fn compute_parity_rejects_empty_mismatched_and_non_finite() {
    assert!(compute_parity(&[], &[]).is_err());
    assert!(matches!(
        compute_parity(&[1.0, 2.0], &[1.0]),
        Err(ArborError::ShapeMismatch {
            expected: 2,
            actual: 1,
            ..
        })
    ));
    assert!(matches!(
        compute_parity(&[1.0, f64::NAN], &[1.0, 2.0]),
        Err(ArborError::InvalidFloat { index: 1, .. })
    ));
    assert!(matches!(
        compute_parity(&[1.0, 2.0], &[f64::NEG_INFINITY, 2.0]),
        Err(ArborError::InvalidFloat { index: 0, .. })
    ));
}

#[test]
fn ground_truth_regression_and_binary_metrics_and_rejections() {
    let y_reg = vec![1.0_f32, 2.0, 3.0, 4.0];
    let p_reg = vec![1.5, 1.5, 3.5, 3.5];
    let rmse = eval_regression_rmse(&y_reg, &p_reg).expect("regression rmse");
    assert!((rmse - 0.5).abs() < 1e-12);
    let reg_full = eval_regression_metrics(&y_reg, &p_reg).expect("regression metrics");
    // Var(y) = 1.25, MSE = 0.25 -> R2 = 1 - 0.25/1.25 = 0.8
    assert!((reg_full.r2 - 0.8).abs() < 1e-12);

    let y_bin = vec![0.0_f32, 1.0, 1.0, 0.0];
    let p_bin = vec![0.2, 0.8, 0.6, 0.7];
    let bm = eval_binary_metrics(&y_bin, &p_bin).expect("binary metrics");
    assert!((bm.accuracy - 0.75).abs() < 1e-12);
    assert!((bm.positive_rate - 0.5).abs() < 1e-12);
    let expected_ll = -(0.8_f64.ln() + 0.8_f64.ln() + 0.6_f64.ln() + 0.3_f64.ln()) / 4.0;
    assert!((bm.logloss - expected_ll).abs() < 1e-12);

    // Reject invalid probability > 1.0 and non-binary label 2.0.
    assert!(eval_binary_metrics(&y_bin, &[0.2, 1.1, 0.5, 0.5]).is_err());
    assert!(eval_binary_metrics(&[0.0, 2.0], &[0.5, 0.5]).is_err());
}

#[test]
fn parse_perf_stat_csv_three_tier_hybrid_and_core_only_l1d_rate() {
    let csv = "\
# started on Wed Dec 16 20:28:45 2026

2013541501,,cpu_atom/cycles/,1176605780,54.00,,
840910529,,cpu_core/cycles/,444598493,23.00,,
599151046,,cpu_lowpower/cycles/,553067476,25.00,,
2791957006,,cpu_atom/instructions/,1176605780,54.00,,
1080025731,,cpu_core/instructions/,444598493,23.00,,
668585346,,cpu_lowpower/instructions/,553067476,25.00,,
26871799,,cpu_atom/cache-references/,1176605780,54.00,,
16730385,,cpu_core/cache-references/,444598493,23.00,,
31989832,,cpu_lowpower/cache-references/,553067476,25.00,,
8713498,,cpu_atom/cache-misses/,1176605780,54.00,,
2653525,,cpu_core/cache-misses/,444598493,23.00,,
9091464,,cpu_lowpower/cache-misses/,553067476,25.00,,
774266896,,cpu_atom/L1-dcache-loads/,1176605780,54.00,,
299894623,,cpu_core/L1-dcache-loads/,444598493,23.00,,
187631715,,cpu_lowpower/L1-dcache-loads/,553067476,25.00,,
<not supported>,,cpu_atom/L1-dcache-load-misses/,0,100.00,,
4804297,,cpu_core/L1-dcache-load-misses/,444598493,23.00,,
<not supported>,,cpu_lowpower/L1-dcache-load-misses/,0,100.00,,
513615262,,cpu_atom/branch-instructions/,1176605780,54.00,,
192017540,,cpu_core/branch-instructions/,444598493,23.00,,
118008002,,cpu_lowpower/branch-instructions/,553067476,25.00,,
5853532,,cpu_atom/branch-misses/,1176605780,54.00,,
2426298,,cpu_core/branch-misses/,444598493,23.00,,
1321239,,cpu_lowpower/branch-misses/,553067476,25.00,,
";

    let summary =
        parse_perf_stat_csv(csv, Some("0-15".to_string()), true).expect("parse 3-tier hybrid csv");
    assert_eq!(summary.per_pmu.len(), 3);
    assert_eq!(
        summary.totals.cycles,
        Some(2_013_541_501 + 840_910_529 + 599_151_046)
    );
    assert_eq!(
        summary.totals.instructions,
        Some(2_791_957_006 + 1_080_025_731 + 668_585_346)
    );
    assert_eq!(summary.not_supported_events.len(), 2);
    assert!(summary.per_pmu["cpu_atom"].l1d_load_misses.is_none());
    assert!(summary.per_pmu["cpu_lowpower"].l1d_load_misses.is_none());
    assert_eq!(summary.per_pmu["cpu_core"].l1d_load_misses, Some(4_804_297));

    // Critical check: `l1d_miss_rate_core` MUST use strictly `cpu_core` loads (299,894,623),
    // NOT total loads across atom+core+lowpower (1,261,793,234).
    let expected_l1d_core = 4_804_297.0 / 299_894_623.0;
    let observed = summary
        .derived
        .l1d_miss_rate_core
        .expect("core l1d miss rate");
    assert!((observed - expected_l1d_core).abs() < 1e-12);

    let expected_ipc = (2_791_957_006.0 + 1_080_025_731.0 + 668_585_346.0)
        / (2_013_541_501.0 + 840_910_529.0 + 599_151_046.0);
    assert!((summary.derived.ipc.expect("ipc") - expected_ipc).abs() < 1e-12);
}

#[test]
fn parse_perf_stat_csv_pinned_single_tier_and_non_hybrid_events() {
    let pinned_csv = "\
<not counted>,,cpu_atom/cycles/,0,0.00,,
735038913,,cpu_core/cycles/,219629252,100.00,,
<not counted>,,cpu_lowpower/cycles/,0,0.00,,
<not counted>,,cpu_atom/instructions/,0,0.00,,
1979361631,,cpu_core/instructions/,219629252,100.00,,
<not counted>,,cpu_lowpower/instructions/,0,0.00,,
<not supported>,,cpu_atom/L1-dcache-load-misses/,0,100.00,,
1809623,,cpu_core/L1-dcache-load-misses/,219629252,100.00,,
<not supported>,,cpu_lowpower/L1-dcache-load-misses/,0,100.00,,
621030733,,cpu_core/L1-dcache-loads/,219629252,100.00,,
";
    let pinned = parse_perf_stat_csv(pinned_csv, Some("0".to_string()), true).expect("pinned csv");
    assert_eq!(pinned.totals.cycles, Some(735_038_913));
    assert!(pinned.per_pmu["cpu_atom"].cycles.is_none());
    assert!(pinned.per_pmu["cpu_lowpower"].cycles.is_none());
    assert_eq!(pinned.not_counted_events.len(), 4);
    assert_eq!(pinned.not_supported_events.len(), 2);
    assert!((pinned.derived.ipc.expect("ipc") - (1_979_361_631.0 / 735_038_913.0)).abs() < 1e-12);

    let non_hybrid_csv = "\
1000000,,cycles:u,500000,100.00,,
2500000,,instructions:u,500000,100.00,,
500000,,L1-dcache-loads:u,500000,100.00,,
10000,,L1-dcache-load-misses:u,500000,100.00,,
40000,,cache-references,500000,100.00,,
4000,,cache-misses,500000,100.00,,
200000,,branch-instructions,500000,100.00,,
2000,,branch-misses,500000,100.00,,
";
    let nh = parse_perf_stat_csv(non_hybrid_csv, None, true).expect("non-hybrid csv");
    assert!(nh.per_pmu.contains_key("default"));
    assert!((nh.derived.ipc.expect("ipc") - 2.5).abs() < 1e-12);
    assert!((nh.derived.l1d_miss_rate_core.expect("l1d") - 0.02).abs() < 1e-12);
    assert!((nh.derived.cache_miss_rate.expect("llc") - 0.10).abs() < 1e-12);
    assert!((nh.derived.branch_miss_rate.expect("br") - 0.01).abs() < 1e-12);

    // Malformed row rejected cleanly.
    assert!(parse_perf_stat_csv("badline\n", None, true).is_err());
}

#[test]
fn command_plan_places_taskset_outside_perf_stat_with_no_scale() {
    let opts = CommandRunOptions {
        pin_cpus: Some("0-5".to_string()),
        perf_stat: true,
        measure_rss_via_time: false,
        scratch_dir: None,
    };
    let plan = build_command_plan(Path::new("/usr/bin/env"), &["true".to_string()], &opts)
        .expect("build plan");

    assert_eq!(plan.program, OsStr::new("taskset"));
    let arg_strs: Vec<String> = plan
        .args
        .iter()
        .map(|s| s.to_string_lossy().into_owned())
        .collect();
    assert_eq!(arg_strs[0], "-c");
    assert_eq!(arg_strs[1], "0-5");
    assert_eq!(arg_strs[2], "perf");
    assert_eq!(arg_strs[3], "stat");
    assert_eq!(arg_strs[4], "-x,");
    assert_eq!(arg_strs[5], "--no-scale");

    // Verify `taskset` does NOT appear after `perf`.
    let perf_pos = arg_strs.iter().position(|a| a == "perf").expect("perf arg");
    assert!(!arg_strs[perf_pos..].iter().any(|a| a == "taskset"));

    // Validate CPU list parser edge cases.
    assert!(validate_cpu_list("0").is_ok());
    assert!(validate_cpu_list("0-5,14-15").is_ok());
    assert!(validate_cpu_list("").is_err());
    assert!(validate_cpu_list("5-2").is_err());
    assert!(validate_cpu_list("0,abc").is_err());
}

#[test]
fn parse_proc_status_vm_hwm_kb() {
    let sample = "Name:\tarborsum-bench\nVmPeak:\t   98304 kB\nVmHWM:\t   24576 kB\n";
    assert_eq!(parse_vm_hwm_kb(sample), Some(24_576));
    assert_eq!(parse_vm_hwm_kb("Name:\tfoo\n"), None);
}

#[test]
fn oracle_binary_discovery_precedence_and_errors() {
    let tmp = TempDirGuard::new("discovery");
    let cli_bin = write_executable_script(tmp.path(), "cli_lgb", "#!/bin/sh\nexit 0\n");
    let env_bin = write_executable_script(tmp.path(), "env_lgb", "#!/bin/sh\nexit 0\n");
    let path_bin = write_executable_script(tmp.path(), DEFAULT_LIGHTGBM_EXE, "#!/bin/sh\nexit 0\n");

    // 1. CLI flag overrides env var and PATH.
    let res1 = resolve_oracle_binary_with(
        Some(&cli_bin),
        Some(env_bin.as_os_str()),
        Some(tmp.path().as_os_str()),
        ENV_LIGHTGBM_BIN,
        DEFAULT_LIGHTGBM_EXE,
    )
    .expect("cli precedence")
    .expect("found");
    assert_eq!(res1.path, cli_bin);
    assert_eq!(res1.source, OracleDiscoverySource::CliFlag);

    // 2. Env var overrides PATH.
    let res2 = resolve_oracle_binary_with(
        None,
        Some(env_bin.as_os_str()),
        Some(tmp.path().as_os_str()),
        ENV_LIGHTGBM_BIN,
        DEFAULT_LIGHTGBM_EXE,
    )
    .expect("env precedence")
    .expect("found");
    assert_eq!(res2.path, env_bin);
    assert_eq!(res2.source, OracleDiscoverySource::EnvVar);

    // 3. PATH lookup finds default executable name.
    let res3 = resolve_oracle_binary_with(
        None,
        None,
        Some(tmp.path().as_os_str()),
        ENV_LIGHTGBM_BIN,
        DEFAULT_LIGHTGBM_EXE,
    )
    .expect("path precedence")
    .expect("found");
    assert_eq!(res3.path, path_bin);
    assert_eq!(res3.source, OracleDiscoverySource::PathLookup);

    // 4. Empty PATH yields Ok(None).
    let res4 = resolve_oracle_binary_with(
        None,
        None,
        Some(OsStr::new("")),
        ENV_XGBOOST_BIN,
        DEFAULT_XGBOOST_EXE,
    )
    .expect("missing on empty PATH");
    assert!(res4.is_none());

    // 5. Explicit broken CLI or env path fails loudly.
    let missing_path = tmp.path().join("does_not_exist");
    assert!(
        resolve_oracle_binary_with(
            Some(&missing_path),
            None,
            None,
            ENV_LIGHTGBM_BIN,
            DEFAULT_LIGHTGBM_EXE,
        )
        .is_err()
    );
    assert!(
        resolve_oracle_binary_with(
            None,
            Some(missing_path.as_os_str()),
            None,
            ENV_XGBOOST_BIN,
            DEFAULT_XGBOOST_EXE,
        )
        .is_err()
    );
}

#[test]
fn missing_oracles_skip_gracefully_by_default_and_fail_when_required() {
    let base_cfg = OracleCompareConfig {
        workloads: vec![WorkloadKind::DenseRegression],
        scale: WorkloadScale::Smoke,
        n_estimators: 5,
        threads: 2,
        require_oracles: false,
        ..OracleCompareConfig::default()
    };

    // Default mode: records Skipped for all engines and produces valid JSON + Markdown.
    let report = run_oracle_compare_with_env(&base_cfg, None, None, Some(OsStr::new("")))
        .expect("graceful skipped run");
    assert_eq!(report.workloads.len(), 1);
    assert_eq!(report.workloads[0].runs.len(), 3);
    assert!(report.workloads[0].parity.is_empty());
    for run in &report.workloads[0].runs {
        assert!(matches!(run.outcome, OracleRunStatus::Skipped { .. }));
    }

    let md = render_oracle_compare_markdown(&report);
    assert!(md.contains("skipped"));
    let json = serde_json::to_string(&report).expect("serialize report");
    let roundtrip: OracleCompareReport = serde_json::from_str(&json).expect("deserialize report");
    assert_eq!(roundtrip.arborsum_version, report.arborsum_version);
    assert_eq!(roundtrip.workloads.len(), 1);
    assert_eq!(
        roundtrip.workloads[0].dataset_checksum_hex,
        report.workloads[0].dataset_checksum_hex
    );
    assert_eq!(roundtrip.workloads[0].runs, report.workloads[0].runs);

    // `--require-oracles`: fails immediately with clear diagnostic.
    let req_cfg = OracleCompareConfig {
        require_oracles: true,
        ..base_cfg
    };
    let err = run_oracle_compare_with_env(&req_cfg, None, None, Some(OsStr::new("")))
        .expect_err("must fail with require_oracles");
    assert!(matches!(
        err,
        ArborError::InvalidConfig {
            field: "require_oracles",
            ..
        }
    ));
}

#[cfg(unix)]
#[test]
fn end_to_end_mock_oracles_regression_and_categorical_binary_reports() {
    let tmp = TempDirGuard::new("mock_oracles");
    let work_dir = tmp.path().join("work");

    // Portable POSIX shell mock for LightGBM CLI (`task=train` & `task=predict`).
    // Verifies `categorical_feature=` is supplied for binary categorical runs, records
    // objective in the model file, and emits deterministic predictions matching row count.
    let mock_lgb_script = r#"#!/bin/sh
set -eu
task=""
data=""
out_model=""
in_model=""
out_result=""
objective=""
cat_feat=""
mode="col"

for arg in "$@"; do
  case "$arg" in
    task=*) task="${arg#task=}" ;;
    data=*) data="${arg#data=}" ;;
    output_model=*) out_model="${arg#output_model=}" ;;
    input_model=*) in_model="${arg#input_model=}" ;;
    output_result=*) out_result="${arg#output_result=}" ;;
    objective=*) objective="${arg#objective=}" ;;
    categorical_feature=*) cat_feat="${arg#categorical_feature=}" ;;
    force_row_wise=true) mode="row" ;;
    force_col_wise=true) mode="col" ;;
  esac
done

if [ "$task" = "train" ]; then
  if [ "$objective" = "binary" ] && [ -z "$cat_feat" ]; then
    echo "missing categorical_feature for categorical-rich test" >&2
    exit 9
  fi
  printf '%s %s %s\n' "$objective" "$mode" "$cat_feat" > "$out_model"
  exit 0
fi

if [ "$task" = "predict" ]; then
  read -r obj m _ < "$in_model"
  awk -F, -v obj="$obj" -v m="$m" '
    {
      if (obj == "binary") {
        p = ($1 > 0.5) ? 0.80 : 0.20
        if (m == "row") p = p + 0.001
        printf "%.12f\n", p
      } else {
        v = $1 * 0.95
        if (m == "row") v = v + 0.002
        printf "%.12f\n", v
      }
    }
  ' "$data" > "$out_result"
  exit 0
fi

echo "unexpected task=$task" >&2
exit 2
"#;

    // Portable POSIX shell mock for `xgb_oracle` C-API driver.
    let mock_xgb_script = r#"#!/bin/sh
set -eu
train_csv=""
test_csv=""
pred_out=""
metrics_out=""
objective=""
cat_cols=""
n_est="10"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --train-csv) train_csv="$2"; shift 2 ;;
    --test-csv) test_csv="$2"; shift 2 ;;
    --pred-out) pred_out="$2"; shift 2 ;;
    --metrics-json-out) metrics_out="$2"; shift 2 ;;
    --objective) objective="$2"; shift 2 ;;
    --cat-cols) cat_cols="$2"; shift 2 ;;
    --n-estimators) n_est="$2"; shift 2 ;;
    *) shift 2 ;;
  esac
done

if [ "$objective" = "binary:logistic" ] && [ -z "$cat_cols" ]; then
  echo "missing --cat-cols for categorical-rich test" >&2
  exit 9
fi

n_train=$(wc -l < "$train_csv")
n_test=$(wc -l < "$test_csv")

awk -F, -v obj="$objective" '
  {
    if (obj == "binary:logistic") {
      p = ($1 > 0.5) ? 0.78 : 0.22
      printf "%.12f\n", p
    } else {
      printf "%.12f\n", ($1 * 0.94 + 0.01)
    }
  }
' "$test_csv" > "$pred_out"

cat > "$metrics_out" <<EOF
{
  "xgboost_version": "3.5.0",
  "n_train": $n_train,
  "n_test": $n_test,
  "n_features": 20,
  "n_estimators": $n_est,
  "csv_parse_ms": 1.25,
  "dmatrix_init_ms": 0.85,
  "iter0_ms": 2.10,
  "iter1_to_n_ms": 6.40,
  "train_wall_ms": 8.50,
  "predict_wall_ms": 0.45,
  "peak_rss_kb": 16384
}
EOF
"#;

    let mock_lgb = write_executable_script(tmp.path(), "mock_lightgbm", mock_lgb_script);
    let mock_xgb = write_executable_script(tmp.path(), "mock_xgb_oracle", mock_xgb_script);

    let cfg = OracleCompareConfig {
        workloads: vec![WorkloadKind::DenseRegression, WorkloadKind::CategoricalRich],
        scale: WorkloadScale::Smoke,
        seed: 42,
        threads: 2,
        n_estimators: 10,
        include_xgb_depthwise: true,
        work_dir: Some(work_dir.clone()),
        require_oracles: true,
        ..OracleCompareConfig::default()
    };

    let report = run_oracle_compare_with_env(
        &cfg,
        Some(mock_lgb.as_os_str()),
        Some(mock_xgb.as_os_str()),
        Some(OsStr::new("")),
    )
    .expect("end-to-end mock oracle run");

    assert_eq!(report.workloads.len(), 2);

    // Check DenseRegression report.
    let reg_wl = &report.workloads[0];
    assert_eq!(reg_wl.workload, "dense-regression");
    assert!(reg_wl.categorical_cols.is_empty());
    assert_eq!(reg_wl.runs.len(), 4);
    assert_eq!(reg_wl.parity.len(), 4);
    for run in &reg_wl.runs {
        match &run.outcome {
            OracleRunStatus::Completed(m) => match &m.eval {
                GroundTruthEval::Regression(r) => assert!(r.r2 > 0.95),
                GroundTruthEval::Binary(_) => panic!("expected regression eval"),
            },
            OracleRunStatus::Skipped { reason } => panic!("unexpected skip: {reason}"),
        }
    }

    // Check CategoricalRich report passed categorical columns and evaluated binary metrics.
    let cat_wl = &report.workloads[1];
    assert_eq!(cat_wl.workload, "categorical-rich");
    assert!(!cat_wl.categorical_cols.is_empty());
    assert_eq!(cat_wl.runs.len(), 4);
    let xgb_run = cat_wl
        .runs
        .iter()
        .find(|r| r.engine == OracleEngine::XgboostLossguide)
        .expect("xgb lossguide run");
    match &xgb_run.outcome {
        OracleRunStatus::Completed(m) => {
            assert_eq!(m.peak_rss_kb, Some(16_384));
            assert!(m.xgb_phases.is_some());
            match &m.eval {
                GroundTruthEval::Binary(b) => assert!((b.accuracy - 1.0).abs() < 1e-12),
                GroundTruthEval::Regression(_) => panic!("expected binary eval"),
            }
        }
        OracleRunStatus::Skipped { reason } => panic!("unexpected skip: {reason}"),
    }

    // Verify cross-oracle parity metrics and JSON + Markdown output writing.
    let lgb_vs_xgb = reg_wl
        .parity
        .iter()
        .find(|p| {
            p.lhs_engine == OracleEngine::LightgbmCol
                && p.rhs_engine == OracleEngine::XgboostLossguide
        })
        .expect("lgb vs xgb parity");
    assert!(lgb_vs_xgb.metrics.pearson_r > 0.9999);

    let json_path = tmp.path().join("out/report.json");
    let md_path = tmp.path().join("out/report.md");
    write_json_file(&report, &json_path).expect("write json report");
    let md = render_oracle_compare_markdown(&report);
    write_text_file(&md, &md_path).expect("write md report");

    let json_back: OracleCompareReport =
        serde_json::from_str(&fs::read_to_string(&json_path).expect("read json"))
            .expect("roundtrip json");
    assert_eq!(json_back.arborsum_version, report.arborsum_version);
    assert_eq!(json_back.workloads.len(), report.workloads.len());
    for (a, b) in json_back.workloads.iter().zip(report.workloads.iter()) {
        assert_eq!(a.workload, b.workload);
        assert_eq!(a.dataset_checksum_hex, b.dataset_checksum_hex);
        assert_eq!(a.categorical_cols, b.categorical_cols);
        assert_eq!(a.runs.len(), b.runs.len());
        assert_eq!(a.parity.len(), b.parity.len());
        for (pa, pb) in a.parity.iter().zip(b.parity.iter()) {
            assert_eq!(pa.lhs_engine, pb.lhs_engine);
            assert_eq!(pa.rhs_engine, pb.rhs_engine);
            assert_rel_close(pa.metrics.rmse, pb.metrics.rmse, "oracle rmse");
            assert_rel_close(
                pa.metrics.pearson_r,
                pb.metrics.pearson_r,
                "oracle pearson_r",
            );
            assert_rel_close(
                pa.metrics.spearman_rho,
                pb.metrics.spearman_rho,
                "oracle spearman_rho",
            );
        }
    }
    assert!(md.contains("Cross-Oracle Numerical Parity"));
    assert!(md.contains("`lightgbm-col` vs `xgboost-lossguide`"));
}

#[test]
fn generate_report_and_csv_file_materialization_are_deterministic() {
    let tmp = TempDirGuard::new("generate");
    let out_dir = tmp.path().join("csvs");

    let report1 = run_generate(
        &[WorkloadKind::DenseRegression, WorkloadKind::CategoricalRich],
        WorkloadScale::Smoke,
        42,
        Some(&out_dir),
    )
    .expect("generate run 1");

    let report2 = run_generate(
        &[WorkloadKind::DenseRegression, WorkloadKind::CategoricalRich],
        WorkloadScale::Smoke,
        42,
        None,
    )
    .expect("generate run 2");

    assert_eq!(report1.workloads.len(), 2);
    assert_eq!(
        report1.workloads[0].checksum_hex,
        report2.workloads[0].checksum_hex
    );
    assert_eq!(
        report1.workloads[1].checksum_hex,
        report2.workloads[1].checksum_hex
    );

    let csv_file = out_dir.join("dense-regression.csv");
    assert!(csv_file.is_file());
    let text = fs::read_to_string(&csv_file).expect("read generated csv");
    let parsed = parse_dataset_csv(&text).expect("parse generated csv");
    assert_eq!(parsed.n_rows, 2_000);
    assert_eq!(parsed.n_cols, 24);

    // Check categorical_feature_indices helper directly on generated CategoricalRich dataset.
    let cat_ds =
        SyntheticSpec::for_workload(WorkloadKind::CategoricalRich, WorkloadScale::Smoke, 42)
            .generate()
            .expect("cat ds");
    let cat_idx = categorical_feature_indices(&cat_ds.feature_kinds);
    assert_eq!(cat_idx, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(report1.workloads[1].categorical_cols, cat_idx);

    // Verify buffered file writer helper directly as well.
    let single_csv = tmp.path().join("cat_only.csv");
    let bytes = write_dataset_csv_file(&cat_ds, &single_csv).expect("write cat csv");
    assert!(bytes > 0);

    let md = render_generate_markdown(&report1);
    assert!(md.contains("`dense-regression`"));
    assert!(md.contains("`categorical-rich`"));
}

#[test]
fn oracle_compare_config_validation_rejects_invalid_fields() {
    let base = OracleCompareConfig::default();
    assert!(base.validate().is_ok());

    let mut bad = base.clone();
    bad.workloads.clear();
    assert!(bad.validate().is_err());

    let mut bad = base.clone();
    bad.threads = 0;
    assert!(bad.validate().is_err());

    let mut bad = base.clone();
    bad.n_estimators = 0;
    assert!(bad.validate().is_err());

    let mut bad = base.clone();
    bad.learning_rate = f64::NAN;
    assert!(bad.validate().is_err());

    let mut bad = base.clone();
    bad.num_leaves = 1;
    assert!(bad.validate().is_err());

    let mut bad = base.clone();
    bad.max_bin = 1;
    assert!(bad.validate().is_err());

    let mut bad = base.clone();
    bad.max_depth = Some(0);
    assert!(bad.validate().is_err());

    let mut bad = base.clone();
    bad.min_data_in_leaf = 0;
    assert!(bad.validate().is_err());

    let mut bad = base.clone();
    bad.train_fraction = 1.0;
    assert!(bad.validate().is_err());

    let mut bad = base;
    bad.pin_cpus = Some("7-2".to_string());
    assert!(bad.validate().is_err());
}

#[test]
fn compute_parity_handles_non_dyadic_constants_and_extreme_scales() {
    // Non-dyadic constant vectors must never turn mean-rounding noise into bogus correlation.
    let c01 = vec![0.1_f64; 3];
    let c07 = vec![0.7_f64; 3];
    let p_const_diff = compute_parity(&c01, &c07).expect("non-dyadic constants");
    assert_eq!(p_const_diff.pearson_r, 0.0);
    assert_eq!(p_const_diff.spearman_rho, 0.0);

    let p_const_same = compute_parity(&c01, &c01).expect("identical non-dyadic constants");
    assert_eq!(p_const_same.pearson_r, 1.0);
    assert_eq!(p_const_same.spearman_rho, 1.0);

    let near_const = vec![0.3_f64, 0.3, 0.3 + 1e-16];
    let p_const_near = compute_parity(&c01, &near_const).expect("constant vs tiny perturbation");
    assert_eq!(p_const_near.pearson_r, 0.0);
    assert_eq!(p_const_near.spearman_rho, 0.0);

    // Large finite inputs (|x| >= 1e155) must not overflow dx*dx into NaN/+inf.
    let big = vec![1e200_f64, -1e200];
    let p_big = compute_parity(&big, &big).expect("large finite identical");
    assert!(p_big.rmse.is_finite() && p_big.rmse == 0.0);
    assert!(p_big.pearson_r.is_finite() && (p_big.pearson_r - 1.0).abs() < 1e-12);
    assert!(p_big.spearman_rho.is_finite() && (p_big.spearman_rho - 1.0).abs() < 1e-12);

    let big_neg = vec![-1e200_f64, 1e200];
    let p_big_neg = compute_parity(&big, &big_neg).expect("large finite anti-correlated");
    assert!(p_big_neg.rmse.is_finite() && (p_big_neg.rmse - 2e200).abs() / 2e200 < 1e-12);
    assert!((p_big_neg.pearson_r + 1.0).abs() < 1e-12);

    // Tiny finite inputs (|x| <= 1e-163) must not underflow dx*dx / diff*diff to 0.
    let tiny_a = vec![1e-200_f64, 2e-200, 3e-200];
    let tiny_b = vec![3e-200_f64, 2e-200, 1e-200];
    let p_tiny = compute_parity(&tiny_a, &tiny_b).expect("tiny finite anti-correlated");
    assert!((p_tiny.pearson_r + 1.0).abs() < 1e-12);
    assert!((p_tiny.spearman_rho + 1.0).abs() < 1e-12);
    assert!(p_tiny.mean_abs_diff > 0.0);
    assert!(p_tiny.rmse >= p_tiny.mean_abs_diff);

    // Overflowing pairwise difference (1e308 - (-1e308) == +inf) must fail explicitly.
    let overflow_err =
        compute_parity(&[1e308_f64], &[-1e308_f64]).expect_err("must reject overflowing diff");
    assert!(matches!(
        overflow_err,
        ArborError::InvalidFloat {
            context: "compute_parity::diff",
            index: 0,
            ..
        }
    ));
}

#[cfg(unix)]
#[test]
fn oracle_high_bit_u64_seed_is_masked_to_signed_bounds() {
    const HIGH_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
    let expected_xgb_seed = HIGH_SEED & (i64::MAX as u64);
    let expected_lgb_seed = (HIGH_SEED & (i32::MAX as u64)) as i32;

    let tmp = TempDirGuard::new("high_seed");
    let lgb_seed_log = tmp.path().join("lgb_seed.txt");
    let xgb_seed_log = tmp.path().join("xgb_seed.txt");

    let mock_lgb_body = format!(
        r#"#!/bin/sh
set -eu
task=""
data=""
out_model=""
out_result=""
for arg in "$@"; do
  case "$arg" in
    task=*) task="${{arg#task=}}" ;;
    data=*) data="${{arg#data=}}" ;;
    output_model=*) out_model="${{arg#output_model=}}" ;;
    output_result=*) out_result="${{arg#output_result=}}" ;;
    seed=*) printf '%s\n' "${{arg#seed=}}" > "{lgb_log}" ;;
  esac
done
if [ "$task" = "train" ]; then
  echo ok > "$out_model"
  exit 0
fi
awk -F, '{{ printf "%.6f\n", $1 }}' "$data" > "$out_result"
"#,
        lgb_log = lgb_seed_log.display()
    );

    let mock_xgb_body = format!(
        r#"#!/bin/sh
set -eu
train_csv=""
test_csv=""
pred_out=""
metrics_out=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --train-csv) train_csv="$2"; shift 2 ;;
    --test-csv) test_csv="$2"; shift 2 ;;
    --pred-out) pred_out="$2"; shift 2 ;;
    --metrics-json-out) metrics_out="$2"; shift 2 ;;
    --seed) printf '%s\n' "$2" > "{xgb_log}"; shift 2 ;;
    *) shift 2 ;;
  esac
done
n_train=$(wc -l < "$train_csv")
n_test=$(wc -l < "$test_csv")
awk -F, '{{ printf "%.6f\n", $1 }}' "$test_csv" > "$pred_out"
cat > "$metrics_out" <<EOF
{{
  "xgboost_version": "3.5.0",
  "n_train": $n_train,
  "n_test": $n_test,
  "n_features": 24,
  "n_estimators": 5,
  "csv_parse_ms": 0.5,
  "dmatrix_init_ms": 0.5,
  "iter0_ms": 1.0,
  "iter1_to_n_ms": 2.0,
  "train_wall_ms": 3.0,
  "predict_wall_ms": 0.2,
  "peak_rss_kb": 8192
}}
EOF
"#,
        xgb_log = xgb_seed_log.display()
    );

    let mock_lgb = write_executable_script(tmp.path(), "mock_lgb_seed", &mock_lgb_body);
    let mock_xgb = write_executable_script(tmp.path(), "mock_xgb_seed", &mock_xgb_body);

    let cfg = OracleCompareConfig {
        workloads: vec![WorkloadKind::DenseRegression],
        scale: WorkloadScale::Smoke,
        seed: HIGH_SEED,
        threads: 2,
        n_estimators: 5,
        require_oracles: true,
        ..OracleCompareConfig::default()
    };

    let _ = run_oracle_compare_with_env(
        &cfg,
        Some(mock_lgb.as_os_str()),
        Some(mock_xgb.as_os_str()),
        Some(OsStr::new("")),
    )
    .expect("high-seed oracle compare");

    let recorded_xgb: u64 = fs::read_to_string(&xgb_seed_log)
        .expect("read xgb seed log")
        .trim()
        .parse()
        .expect("parse xgb seed");
    assert!(recorded_xgb <= i64::MAX as u64);
    assert_eq!(recorded_xgb, expected_xgb_seed);

    let recorded_lgb: i32 = fs::read_to_string(&lgb_seed_log)
        .expect("read lgb seed log")
        .trim()
        .parse()
        .expect("parse lgb seed");
    assert_eq!(recorded_lgb, expected_lgb_seed);
}

#[test]
fn perf_probe_classification_rejects_not_supported_and_not_counted_cycles() {
    let not_supported = "<not supported>,,cycles,0,100.00,,\n";
    let res1 = classify_perf_probe_output(true, "exit status: 0", not_supported, Some(1), vec![]);
    assert!(matches!(res1, PerfAvailability::Unavailable { .. }));

    let all_not_counted = "\
<not counted>,,cpu_atom/cycles/,0,0.00,,
<not counted>,,cpu_core/cycles/,0,0.00,,
<not counted>,,cpu_lowpower/cycles/,0,0.00,,
";
    let res2 = classify_perf_probe_output(
        true,
        "exit status: 0",
        all_not_counted,
        Some(1),
        vec!["cpu_core".to_string()],
    );
    assert!(matches!(res2, PerfAvailability::Unavailable { .. }));

    let valid_hybrid = "\
<not counted>,,cpu_atom/cycles/,0,0.00,,
2827019,,cpu_core/cycles/,2076168,100.00,,
<not counted>,,cpu_lowpower/cycles/,0,0.00,,
";
    let res3 = classify_perf_probe_output(
        true,
        "exit status: 0",
        valid_hybrid,
        Some(1),
        vec!["cpu_core".to_string()],
    );
    assert_eq!(
        res3,
        PerfAvailability::Available {
            paranoid_level: Some(1),
            hybrid_pmus: vec!["cpu_core".to_string()],
        }
    );

    let blocked = "Access to performance monitoring and observability operations is limited.\n";
    let res4 = classify_perf_probe_output(false, "exit status: 255", blocked, Some(4), vec![]);
    assert_eq!(res4, PerfAvailability::BlockedByParanoid { level: 4 });
}

#[test]
fn m1_bench_cli_parses_all_options_and_emits_json_and_markdown() {
    let tmp = TempDirGuard::new("m1_cli");
    let json_path = tmp.path().join("reports/m1.json");
    let md_path = tmp.path().join("reports/m1.md");

    let output = Command::new(env!("CARGO_BIN_EXE_arborsum-bench"))
        .args([
            "bench-m1",
            "--suite",
            "all",
            "--schedule",
            "both",
            "--threads",
            "2",
            "--spin-iters",
            "64",
            "--smoke",
            "--json-out",
        ])
        .arg(&json_path)
        .arg("--md-out")
        .arg(&md_path)
        .output()
        .expect("execute arborsum-bench bench-m1");

    assert!(
        output.status.success(),
        "bench-m1 CLI failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("valid utf8 stdout");
    assert!(stdout.contains("# ArborSum M1 Micro-Benchmark Report"));
    assert!(stdout.contains("`empty_barrier`"));
    assert!(stdout.contains("`small_leaf_64x256`"));
    assert!(stdout.contains("`med_leaf_64x4096`"));
    assert!(stdout.contains("`false_sharing`"));
    assert!(stdout.contains("`arena_reuse`"));

    let md_file = fs::read_to_string(&md_path).expect("read markdown output");
    assert_eq!(md_file, stdout);

    let json_text = fs::read_to_string(&json_path).expect("read json output");
    let report: M1BenchReport = serde_json::from_str(&json_text).expect("parse bench-m1 json");
    assert_eq!(report.suite, "all");
    assert_eq!(report.schedule, "both");
    assert_eq!(report.requested_threads, Some(2));
    assert_eq!(report.effective_threads, 2);
    assert_eq!(report.spin_iters, 64);
    assert!(report.smoke);
    assert_eq!(report.entries.len(), 9);
    assert_eq!(report.ratios.len(), 4);
}

#[test]
fn m1_bench_cli_rejects_zero_threads_and_excessive_threads_cleanly() {
    let output = Command::new(env!("CARGO_BIN_EXE_arborsum-bench"))
        .args([
            "bench-m1",
            "--suite",
            "empty-barrier",
            "--smoke",
            "--threads",
            "0",
        ])
        .output()
        .expect("execute arborsum-bench bench-m1 --threads 0");

    assert!(!output.status.success(), "--threads 0 must fail cleanly");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("arborsum-bench error") && stderr.contains("num_threads"),
        "unexpected stderr: {stderr}"
    );

    let err_zero = run_m1_bench(&M1BenchConfig {
        suite: M1Suite::EmptyBarrier,
        threads: Some(0),
        smoke: true,
        ..M1BenchConfig::default()
    })
    .expect_err("threads=Some(0) must return InvalidConfig");
    assert!(matches!(
        err_zero,
        ArborError::InvalidConfig {
            field: "num_threads",
            ..
        }
    ));

    let err_too_many = run_m1_bench(&M1BenchConfig {
        suite: M1Suite::EmptyBarrier,
        threads: Some(MAX_POOL_THREADS + 1),
        smoke: true,
        ..M1BenchConfig::default()
    })
    .expect_err("threads > MAX_POOL_THREADS must return InvalidConfig");
    assert!(matches!(
        err_too_many,
        ArborError::InvalidConfig {
            field: "num_threads",
            ..
        }
    ));
}

#[test]
fn m1_bench_smoke_full_suite_auto_topology_reports_all_five_benchmarks() {
    let cfg = M1BenchConfig {
        suite: M1Suite::All,
        schedule: LeafSchedule::Both,
        threads: None,
        spin_iters: DEFAULT_SPIN_ITERS,
        smoke: true,
    };
    let report = run_m1_bench(&cfg).expect("full smoke suite");

    assert_eq!(report.requested_threads, None);
    assert_eq!(
        report.effective_threads,
        report.topology.default_num_threads
    );
    assert!(report.effective_threads >= 1);
    assert!(!report.topology.online_cpus.is_empty());
    assert!(!report.topology.allowed_cpus.is_empty());
    assert_eq!(report.entries.len(), 9);
    assert_eq!(report.ratios.len(), 4);

    for entry in &report.entries {
        assert!(entry.stats.min_ns.is_finite() && entry.stats.min_ns >= 0.0);
        assert!(entry.stats.median_ns.is_finite() && entry.stats.median_ns >= entry.stats.min_ns);
        assert!(entry.stats.p95_ns.is_finite() && entry.stats.p95_ns <= entry.stats.max_ns);
        assert!(entry.stats.p99_ns.is_finite() && entry.stats.p99_ns <= entry.stats.max_ns);
        assert!(entry.stats.mean_ns.is_finite() && entry.stats.mean_ns >= 0.0);
        assert!(entry.stats.total_ms.is_finite() && entry.stats.total_ms >= 0.0);
        assert_eq!(entry.checksum_hex, format!("0x{:016x}", entry.checksum_u64));
    }

    let unpadded = report
        .entries
        .iter()
        .find(|e| e.benchmark == "false_sharing" && e.variant == "unpadded")
        .expect("unpadded entry");
    let padded = report
        .entries
        .iter()
        .find(|e| e.benchmark == "false_sharing" && e.variant == "cache_padded_128b")
        .expect("padded entry");
    assert_eq!(unpadded.checksum_u64, padded.checksum_u64);

    let heap = report
        .entries
        .iter()
        .find(|e| e.benchmark == "arena_reuse" && e.variant == "per_iter_heap_vec")
        .expect("heap_vec entry");
    let arena = report
        .entries
        .iter()
        .find(|e| e.benchmark == "arena_reuse" && e.variant == "scratch_arena_reuse")
        .expect("arena_reuse entry");
    assert_eq!(heap.checksum_u64, arena.checksum_u64);

    for ratio in &report.ratios {
        assert!(ratio.median_speedup_ratio.is_finite() && ratio.median_speedup_ratio >= 0.0);
        assert!(ratio.mean_speedup_ratio.is_finite() && ratio.mean_speedup_ratio >= 0.0);
    }
}

#[test]
fn m1_bench_leaf_static_dynamic_and_sequential_reference_exact_parity() {
    let small_ref = compute_leaf_reference_checksum(M1_SMALL_LEAF_ROWS, 20)
        .expect("small-leaf sequential reference checksum");
    let med_ref = compute_leaf_reference_checksum(M1_MED_LEAF_ROWS, 10)
        .expect("med-leaf sequential reference checksum");

    let mut small_seen = Vec::new();
    let mut med_seen = Vec::new();

    for threads in [1usize, 3, 4] {
        let small_report = run_m1_bench(&M1BenchConfig {
            suite: M1Suite::SmallLeaf,
            schedule: LeafSchedule::Both,
            threads: Some(threads),
            spin_iters: DEFAULT_SPIN_ITERS,
            smoke: true,
        })
        .expect("small-leaf run");
        assert_eq!(small_report.entries.len(), 2);
        assert_eq!(small_report.ratios.len(), 1);
        let st = &small_report.entries[0];
        let dy = &small_report.entries[1];
        assert_eq!(st.variant, "static");
        assert_eq!(dy.variant, "dynamic");
        assert_eq!(st.checksum_u64, small_ref);
        assert_eq!(dy.checksum_u64, small_ref);
        assert_eq!(st.checksum_u64, dy.checksum_u64);
        assert_eq!(st.max_ref_error, Some(0.0));
        assert_eq!(dy.max_ref_error, Some(0.0));
        small_seen.push((st.checksum_u64, dy.checksum_u64));

        let med_report = run_m1_bench(&M1BenchConfig {
            suite: M1Suite::MedLeaf,
            schedule: LeafSchedule::Both,
            threads: Some(threads),
            spin_iters: DEFAULT_SPIN_ITERS,
            smoke: true,
        })
        .expect("med-leaf run");
        assert_eq!(med_report.entries.len(), 2);
        assert_eq!(med_report.ratios.len(), 1);
        let mst = &med_report.entries[0];
        let mdy = &med_report.entries[1];
        assert_eq!(mst.variant, "static");
        assert_eq!(mdy.variant, "dynamic");
        assert_eq!(mst.checksum_u64, med_ref);
        assert_eq!(mdy.checksum_u64, med_ref);
        assert_eq!(mst.checksum_u64, mdy.checksum_u64);
        assert_eq!(mst.max_ref_error, Some(0.0));
        assert_eq!(mdy.max_ref_error, Some(0.0));
        med_seen.push((mst.checksum_u64, mdy.checksum_u64));
    }

    assert!(
        small_seen
            .iter()
            .all(|&(s, d)| s == small_ref && d == small_ref)
    );
    assert!(med_seen.iter().all(|&(s, d)| s == med_ref && d == med_ref));
}

#[test]
fn m1_bench_suite_and_schedule_filters_run_exact_subsets() {
    let st_only = run_m1_bench(&M1BenchConfig {
        suite: M1Suite::SmallLeaf,
        schedule: LeafSchedule::Static,
        threads: Some(2),
        spin_iters: 64,
        smoke: true,
    })
    .expect("small-leaf static only");
    assert_eq!(st_only.entries.len(), 1);
    assert_eq!(st_only.entries[0].benchmark, "small_leaf_64x256");
    assert_eq!(st_only.entries[0].variant, "static");
    assert!(st_only.ratios.is_empty());

    let dy_only = run_m1_bench(&M1BenchConfig {
        suite: M1Suite::MedLeaf,
        schedule: LeafSchedule::Dynamic,
        threads: Some(2),
        spin_iters: 64,
        smoke: true,
    })
    .expect("med-leaf dynamic only");
    assert_eq!(dy_only.entries.len(), 1);
    assert_eq!(dy_only.entries[0].benchmark, "med_leaf_64x4096");
    assert_eq!(dy_only.entries[0].variant, "dynamic");
    assert!(dy_only.ratios.is_empty());

    let barrier_only = run_m1_bench(&M1BenchConfig {
        suite: M1Suite::EmptyBarrier,
        schedule: LeafSchedule::Both,
        threads: Some(2),
        spin_iters: 64,
        smoke: true,
    })
    .expect("empty-barrier only");
    assert_eq!(barrier_only.entries.len(), 1);
    assert_eq!(barrier_only.entries[0].benchmark, "empty_barrier");
    assert_eq!(barrier_only.entries[0].batch_size, 10);
    assert!(barrier_only.ratios.is_empty());

    let fs_only = run_m1_bench(&M1BenchConfig {
        suite: M1Suite::FalseSharing,
        schedule: LeafSchedule::Both,
        threads: Some(2),
        spin_iters: 64,
        smoke: true,
    })
    .expect("false-sharing only");
    assert_eq!(fs_only.entries.len(), 2);
    assert_eq!(fs_only.ratios.len(), 1);
    assert_eq!(fs_only.ratios[0].benchmark, "false_sharing");

    let arena_only = run_m1_bench(&M1BenchConfig {
        suite: M1Suite::ArenaReuse,
        schedule: LeafSchedule::Both,
        threads: Some(2),
        spin_iters: 64,
        smoke: true,
    })
    .expect("arena-reuse only");
    assert_eq!(arena_only.entries.len(), 2);
    assert_eq!(arena_only.ratios.len(), 1);
    assert_eq!(arena_only.ratios[0].benchmark, "arena_reuse");
}

#[test]
fn m1_bench_json_and_markdown_report_roundtrip() {
    let tmp = TempDirGuard::new("m1_roundtrip");
    let json_path = tmp.path().join("m1_report.json");
    let md_path = tmp.path().join("m1_report.md");

    let report = run_m1_bench(&M1BenchConfig {
        suite: M1Suite::All,
        schedule: LeafSchedule::Both,
        threads: Some(3),
        spin_iters: 128,
        smoke: true,
    })
    .expect("m1 smoke run");

    write_json_file(&report, &json_path).expect("write m1 json");
    let md = render_m1_bench_markdown(&report);
    write_text_file(&md, &md_path).expect("write m1 markdown");

    let loaded: M1BenchReport =
        serde_json::from_str(&fs::read_to_string(&json_path).expect("read json"))
            .expect("deserialize m1 json");
    assert_eq!(loaded.arborsum_version, report.arborsum_version);
    assert_eq!(loaded.suite, report.suite);
    assert_eq!(loaded.schedule, report.schedule);
    assert_eq!(loaded.requested_threads, report.requested_threads);
    assert_eq!(loaded.effective_threads, report.effective_threads);
    assert_eq!(loaded.spin_iters, report.spin_iters);
    assert_eq!(loaded.smoke, report.smoke);
    assert_eq!(loaded.topology, report.topology);
    assert_eq!(loaded.entries.len(), report.entries.len());
    assert_eq!(loaded.ratios.len(), report.ratios.len());
    for (a, b) in loaded.entries.iter().zip(report.entries.iter()) {
        assert_eq!(a.benchmark, b.benchmark);
        assert_eq!(a.variant, b.variant);
        assert_eq!(a.checksum_u64, b.checksum_u64);
        assert_eq!(a.checksum_hex, b.checksum_hex);
        match (a.max_ref_error, b.max_ref_error) {
            (Some(ae), Some(be)) => assert_rel_close(ae, be, "m1 max_ref_error"),
            (None, None) => {}
            (ae, be) => panic!("m1 max_ref_error presence mismatch: a={ae:?}, b={be:?}"),
        }
        assert_rel_close(a.stats.median_ns, b.stats.median_ns, "m1 median_ns");
        assert_rel_close(a.stats.p95_ns, b.stats.p95_ns, "m1 p95_ns");
        assert_rel_close(a.stats.mean_ns, b.stats.mean_ns, "m1 mean_ns");
    }

    let md_back = fs::read_to_string(&md_path).expect("read markdown");
    assert!(md_back.contains("## Micro-Benchmark Latencies"));
    assert!(md_back.contains("## Speedup & Schedule Ratios"));
    assert!(md_back.contains("- **CPU Topology:**"));
    assert!(md_back.contains("`per_iter_heap_vec`"));
    assert!(md_back.contains("`scratch_arena_reuse`"));
}

#[test]
fn m1_bench_spin_zero_passive_mode_completes_cleanly() {
    let report = run_m1_bench(&M1BenchConfig {
        suite: M1Suite::All,
        schedule: LeafSchedule::Both,
        threads: Some(3),
        spin_iters: 0,
        smoke: true,
    })
    .expect("spin_iters=0 smoke run");
    assert_eq!(report.spin_iters, 0);
    assert_eq!(report.effective_threads, 3);
    assert_eq!(report.entries.len(), 9);
}

#[test]
fn m2_bench_cli_parses_all_options_and_emits_json_and_markdown() {
    let tmp = TempDirGuard::new("m2_cli");
    let json_path = tmp.path().join("reports/m2.json");
    let md_path = tmp.path().join("reports/m2.md");

    let output = Command::new(env!("CARGO_BIN_EXE_arborsum-bench"))
        .args([
            "bench-m2",
            "--suite",
            "all",
            "--scale",
            "standard",
            "--threads",
            "2",
            "--spin-iters",
            "64",
            "--deterministic",
            "both",
            "--backend",
            "both",
            "--smoke",
            "--json-out",
        ])
        .arg(&json_path)
        .arg("--md-out")
        .arg(&md_path)
        .output()
        .expect("execute arborsum-bench bench-m2");

    assert!(
        output.status.success(),
        "bench-m2 CLI failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("valid utf8 stdout");
    assert!(stdout.contains("# ArborSum M2 Micro-Benchmark Report"));
    assert!(stdout.contains("`dense_row_stream`"));
    assert!(stdout.contains("`wide_sparse_csr_stream`"));
    assert!(stdout.contains("`root_contiguous_50_50`"));
    assert!(stdout.contains("`scattered_leaf_32k_50_50`"));
    assert!(stdout.contains("`categorical_bitset_50_50`"));
    assert!(stdout.contains("`sparse_95_active`"));
    assert!(stdout.contains("`sparse_999_active`"));
    assert!(stdout.contains("`sparse_999_omitted_leaf`"));

    let md_file = fs::read_to_string(&md_path).expect("read markdown output");
    assert_eq!(md_file, stdout);

    let json_text = fs::read_to_string(&json_path).expect("read json output");
    let report: M2BenchReport = serde_json::from_str(&json_text).expect("parse bench-m2 json");
    assert_eq!(report.suite, "all");
    assert_eq!(report.scale, "smoke");
    assert_eq!(report.requested_threads, Some(2));
    assert_eq!(report.effective_threads, 2);
    assert_eq!(report.spin_iters, 64);
    assert_eq!(report.deterministic_mode, "both");
    assert_eq!(report.backend_mode, "both");
    assert_eq!(report.avx2_available, is_avx2_available());
    assert!(report.smoke);
    assert_eq!(report.quantize_entries.len(), 2);
    assert!(!report.partition_entries.is_empty());
    assert!(!report.speedups.is_empty());
}

#[test]
fn m2_bench_cli_rejects_zero_threads_excessive_threads_and_invalid_pin_cpus() {
    let output = Command::new(env!("CARGO_BIN_EXE_arborsum-bench"))
        .args([
            "bench-m2",
            "--suite",
            "quantize-dense",
            "--smoke",
            "--threads",
            "0",
        ])
        .output()
        .expect("execute arborsum-bench bench-m2 --threads 0");

    assert!(!output.status.success(), "--threads 0 must fail cleanly");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("arborsum-bench error") && stderr.contains("num_threads"),
        "unexpected stderr: {stderr}"
    );

    let err_zero = run_m2_bench(&M2BenchConfig {
        suite: M2Suite::QuantizeDense,
        threads: Some(0),
        smoke: true,
        ..M2BenchConfig::default()
    })
    .expect_err("threads=Some(0) must return InvalidConfig");
    assert!(matches!(
        err_zero,
        ArborError::InvalidConfig {
            field: "num_threads",
            ..
        }
    ));

    let err_too_many = run_m2_bench(&M2BenchConfig {
        suite: M2Suite::QuantizeDense,
        threads: Some(MAX_POOL_THREADS + 1),
        smoke: true,
        ..M2BenchConfig::default()
    })
    .expect_err("threads > MAX_POOL_THREADS must return InvalidConfig");
    assert!(matches!(
        err_too_many,
        ArborError::InvalidConfig {
            field: "num_threads",
            ..
        }
    ));

    let err_pin = run_m2_bench(&M2BenchConfig {
        suite: M2Suite::QuantizeDense,
        threads: Some(2),
        smoke: true,
        pin_cpus: Some("7-2".to_string()),
        ..M2BenchConfig::default()
    })
    .expect_err("reversed pin_cpus must return InvalidConfig");
    assert!(matches!(
        err_pin,
        ArborError::InvalidConfig {
            field: "pin_cpus",
            ..
        }
    ));
}

#[test]
fn m2_bench_smoke_full_suite_auto_topology_verifies_all_metrics_and_parity() {
    let cfg = M2BenchConfig {
        suite: M2Suite::All,
        scale: M2Scale::Smoke,
        threads: None,
        spin_iters: DEFAULT_SPIN_ITERS,
        deterministic: M2DeterminismMode::Both,
        backend: M2BackendMode::Both,
        smoke: true,
        perf_stat: false,
        pin_cpus: None,
    };
    let report = run_m2_bench(&cfg).expect("m2 full smoke suite");

    assert_eq!(report.requested_threads, None);
    assert_eq!(
        report.effective_threads,
        report.topology.default_num_threads
    );
    assert!(report.effective_threads >= 1);
    assert_eq!(report.quantize_entries.len(), 2);

    for q in &report.quantize_entries {
        assert!(q.parity_verified);
        assert!(q.pass1_median_ms.is_finite() && q.pass1_median_ms >= 0.0);
        assert!(q.pass2_median_ms.is_finite() && q.pass2_median_ms >= 0.0);
        assert!(q.total_stats.min_ns.is_finite() && q.total_stats.min_ns >= 0.0);
        assert!(q.total_stats.median_ns >= q.total_stats.min_ns);
        assert!(q.total_stats.p95_ns <= q.total_stats.max_ns);
        assert!(q.throughput_mrows_per_sec.is_finite() && q.throughput_mrows_per_sec > 0.0);
        assert!(q.logical_gb_per_sec.is_finite() && q.logical_gb_per_sec > 0.0);
        assert!(q.physical_gb_per_sec.is_finite() && q.physical_gb_per_sec > 0.0);
        assert_eq!(q.checksum_hex, format!("0x{:016x}", q.checksum_u64));
    }

    for p in &report.partition_entries {
        assert!(p.stats.min_ns.is_finite() && p.stats.min_ns >= 0.0);
        assert!(p.stats.median_ns >= p.stats.min_ns);
        assert!(p.stats.p95_ns <= p.stats.max_ns);
        assert!(p.stats.mean_ns.is_finite() && p.stats.mean_ns >= 0.0);
        assert!(p.throughput_mrows_per_sec.is_finite() && p.throughput_mrows_per_sec > 0.0);
        assert!(p.throughput_gb_per_sec.is_finite() && p.throughput_gb_per_sec > 0.0);
        assert_eq!(p.left_count + p.right_count, p.partitioned_rows);
        assert_eq!(
            p.ordered_checksum_hex,
            format!("0x{:016x}", p.ordered_checksum_u64)
        );
        assert_eq!(
            p.multiset_checksum_hex,
            format!("0x{:016x}", p.multiset_checksum_u64)
        );
    }

    assert!(!report.speedups.is_empty());
    for s in &report.speedups {
        assert!(s.median_speedup_ratio.is_finite() && s.median_speedup_ratio > 0.0);
        assert!(s.mean_speedup_ratio.is_finite() && s.mean_speedup_ratio > 0.0);
    }
}

#[test]
fn m2_bench_scalar_vs_avx2_and_deterministic_1t_vs_nt_exact_checksum_parity() {
    let mut reference_by_workload: Vec<(&'static str, u64, u64, usize, usize)> = Vec::new();
    let workloads = [
        "root_contiguous_50_50",
        "scattered_leaf_32k_50_50",
        "categorical_bitset_50_50",
    ];

    for threads in [1usize, 3, 4] {
        let report = run_m2_bench(&M2BenchConfig {
            suite: M2Suite::PartitionDense,
            scale: M2Scale::Smoke,
            threads: Some(threads),
            spin_iters: 64,
            deterministic: M2DeterminismMode::Both,
            backend: M2BackendMode::Both,
            smoke: true,
            perf_stat: false,
            pin_cpus: None,
        })
        .expect("partition-dense parity run");

        for &wl in &workloads {
            let entries: Vec<_> = report
                .partition_entries
                .iter()
                .filter(|e| e.workload == wl)
                .collect();
            let branchy = entries
                .iter()
                .find(|e| e.variant == "scalar_branchy_1t")
                .expect("scalar_branchy_1t entry");
            let scalar1 = entries
                .iter()
                .find(|e| e.variant == "scalar_branchless_1t")
                .expect("scalar_branchless_1t entry");

            assert_eq!(branchy.ordered_checksum_u64, scalar1.ordered_checksum_u64);
            assert_eq!(branchy.multiset_checksum_u64, scalar1.multiset_checksum_u64);
            assert_eq!(branchy.left_count, scalar1.left_count);
            assert_eq!(branchy.right_count, scalar1.right_count);

            for e in &entries {
                assert_eq!(e.multiset_checksum_u64, scalar1.multiset_checksum_u64);
                assert_eq!(e.left_count, scalar1.left_count);
                assert_eq!(e.right_count, scalar1.right_count);
                if e.deterministic {
                    assert_eq!(e.ordered_checksum_u64, scalar1.ordered_checksum_u64);
                }
            }

            if is_avx2_available() {
                let avx1 = entries
                    .iter()
                    .find(|e| e.variant == "avx2_det_1t")
                    .expect("avx2_det_1t entry");
                assert_eq!(avx1.ordered_checksum_u64, scalar1.ordered_checksum_u64);
                assert!(report.speedups.iter().any(|s| {
                    s.workload == wl
                        && s.baseline_variant == "scalar_branchless_1t"
                        && s.optimized_variant == "avx2_det_1t"
                }));
                if threads > 1 {
                    let avx_nt = entries
                        .iter()
                        .find(|e| e.variant == "avx2_det_nt")
                        .expect("avx2_det_nt entry");
                    assert_eq!(avx_nt.ordered_checksum_u64, avx1.ordered_checksum_u64);
                    assert!(report.speedups.iter().any(|s| {
                        s.workload == wl
                            && s.baseline_variant == "scalar_det_nt"
                            && s.optimized_variant == "avx2_det_nt"
                    }));
                }
            }

            if threads == 1 {
                reference_by_workload.push((
                    wl,
                    scalar1.ordered_checksum_u64,
                    scalar1.multiset_checksum_u64,
                    scalar1.left_count,
                    scalar1.right_count,
                ));
            } else {
                let &(_, exp_ord, exp_ms, exp_l, exp_r) = reference_by_workload
                    .iter()
                    .find(|(name, ..)| *name == wl)
                    .expect("saved 1T reference");
                assert_eq!(scalar1.ordered_checksum_u64, exp_ord);
                assert_eq!(scalar1.multiset_checksum_u64, exp_ms);
                assert_eq!(scalar1.left_count, exp_l);
                assert_eq!(scalar1.right_count, exp_r);
            }
        }
    }
}

#[test]
fn m2_bench_quantization_compression_ratio_and_zero_dummy_gap_sanity() {
    let report = run_m2_bench(&M2BenchConfig {
        suite: M2Suite::StreamingQuantize,
        scale: M2Scale::Smoke,
        threads: Some(2),
        spin_iters: 64,
        smoke: true,
        ..M2BenchConfig::default()
    })
    .expect("streaming-quantize smoke run");

    assert_eq!(report.quantize_entries.len(), 2);
    assert!(report.partition_entries.is_empty());

    let dense = &report.quantize_entries[0];
    assert_eq!(dense.benchmark, "dense_row_stream");
    assert_eq!(dense.n_rows, 2_000);
    assert_eq!(dense.n_cols, 24);
    assert_eq!(dense.num_dense_u8_cols, 24);
    assert_eq!(dense.num_sparse_u8_cols, 0);
    assert_eq!(dense.sparse_total_nnz, 0);
    assert!(dense.parity_verified);
    assert!(dense.quantized_memory_bytes >= dense.column_data_bytes);
    // Low-cardinality (<= 16 bin) dense columns pack into 0.5 B/row `DenseU4` (up to 8x vs f32,
    // 16x vs f64), raising aggregate dense compression above the Stage 1A 4x/8x `DenseU8` cap.
    assert!(
        dense.compression_vs_f32 > 3.5 && dense.compression_vs_f32 <= 8.2,
        "unexpected dense f32 compression ratio: {}",
        dense.compression_vs_f32
    );
    assert!(
        dense.compression_vs_f64 > 7.0 && dense.compression_vs_f64 <= 16.4,
        "unexpected dense f64 compression ratio: {}",
        dense.compression_vs_f64
    );

    let sparse = &report.quantize_entries[1];
    assert_eq!(sparse.benchmark, "wide_sparse_csr_stream");
    assert_eq!(sparse.n_rows, 2_000);
    assert_eq!(sparse.n_cols, 120);
    assert!(sparse.csr_nnz.is_some_and(|nnz| nnz > 0));
    assert!(sparse.csr_density.is_some_and(|d| d > 0.0 && d < 0.5));
    assert!(sparse.num_sparse_u8_cols > 0);
    assert!(sparse.parity_verified);
    assert!(
        sparse.compression_vs_f32 > 4.0,
        "expected > 4.0x compression on wide sparse matrix, got {:.2}x",
        sparse.compression_vs_f32
    );
    assert!(sparse.compression_vs_f64 > 8.0);

    // Determinism across repeated runs.
    let repeat = run_m2_bench(&M2BenchConfig {
        suite: M2Suite::StreamingQuantize,
        scale: M2Scale::Smoke,
        threads: Some(4),
        spin_iters: 64,
        smoke: true,
        ..M2BenchConfig::default()
    })
    .expect("streaming-quantize 4T repeat");
    assert_eq!(dense.checksum_u64, repeat.quantize_entries[0].checksum_u64);
    assert_eq!(sparse.checksum_u64, repeat.quantize_entries[1].checksum_u64);
}

#[test]
fn m2_bench_partition_sparse_matches_dense_reference_and_omitted_leaf_parity() {
    let report = run_m2_bench(&M2BenchConfig {
        suite: M2Suite::PartitionSparse,
        scale: M2Scale::Smoke,
        threads: Some(4),
        spin_iters: 64,
        deterministic: M2DeterminismMode::Both,
        smoke: true,
        ..M2BenchConfig::default()
    })
    .expect("partition-sparse smoke run");

    assert!(report.quantize_entries.is_empty());
    assert_eq!(report.partition_entries.len(), 12);
    assert_eq!(report.speedups.len(), 9);

    for wl in [
        "sparse_95_active",
        "sparse_999_active",
        "sparse_999_omitted_leaf",
    ] {
        let dense_ref = report
            .partition_entries
            .iter()
            .find(|e| e.workload == wl && e.variant == "dense_ref_1t")
            .expect("dense_ref_1t");
        let sp1 = report
            .partition_entries
            .iter()
            .find(|e| e.workload == wl && e.variant == "sparse_det_1t")
            .expect("sparse_det_1t");
        let sp_nt = report
            .partition_entries
            .iter()
            .find(|e| e.workload == wl && e.variant == "sparse_det_nt")
            .expect("sparse_det_nt");
        let sp_fast = report
            .partition_entries
            .iter()
            .find(|e| e.workload == wl && e.variant == "sparse_fast_nt")
            .expect("sparse_fast_nt");

        assert_eq!(sp1.ordered_checksum_u64, dense_ref.ordered_checksum_u64);
        assert_eq!(sp_nt.ordered_checksum_u64, dense_ref.ordered_checksum_u64);
        assert_eq!(
            sp_fast.multiset_checksum_u64,
            dense_ref.multiset_checksum_u64
        );
        assert_eq!(sp_fast.left_count, dense_ref.left_count);
        assert_eq!(sp_fast.right_count, dense_ref.right_count);

        if wl == "sparse_999_omitted_leaf" {
            assert_eq!(sp1.left_count, sp1.partitioned_rows);
            assert_eq!(sp1.right_count, 0);
            assert!(sp1.batch_size > 1);
        }
    }
}

#[test]
fn m2_bench_suite_backend_and_determinism_filters_run_exact_subsets() {
    let q_dense = run_m2_bench(&M2BenchConfig {
        suite: M2Suite::QuantizeDense,
        threads: Some(2),
        smoke: true,
        ..M2BenchConfig::default()
    })
    .expect("quantize-dense only");
    assert_eq!(q_dense.quantize_entries.len(), 1);
    assert_eq!(q_dense.quantize_entries[0].benchmark, "dense_row_stream");
    assert!(q_dense.partition_entries.is_empty());

    let q_sparse = run_m2_bench(&M2BenchConfig {
        suite: M2Suite::QuantizeSparse,
        threads: Some(2),
        smoke: true,
        ..M2BenchConfig::default()
    })
    .expect("quantize-sparse only");
    assert_eq!(q_sparse.quantize_entries.len(), 1);
    assert_eq!(
        q_sparse.quantize_entries[0].benchmark,
        "wide_sparse_csr_stream"
    );
    assert!(q_sparse.partition_entries.is_empty());

    let scalar_det = run_m2_bench(&M2BenchConfig {
        suite: M2Suite::PartitionDense,
        threads: Some(2),
        deterministic: M2DeterminismMode::True,
        backend: M2BackendMode::Scalar,
        smoke: true,
        ..M2BenchConfig::default()
    })
    .expect("partition-dense scalar deterministic only");
    assert!(!scalar_det.partition_entries.is_empty());
    assert!(
        scalar_det
            .partition_entries
            .iter()
            .all(|e| e.deterministic && e.backend.starts_with("scalar"))
    );

    let fast_only = run_m2_bench(&M2BenchConfig {
        suite: M2Suite::PartitionDense,
        threads: Some(2),
        deterministic: M2DeterminismMode::False,
        backend: M2BackendMode::Scalar,
        smoke: true,
        ..M2BenchConfig::default()
    })
    .expect("partition-dense scalar fast only");
    assert_eq!(fast_only.partition_entries.len(), 3);
    assert!(
        fast_only
            .partition_entries
            .iter()
            .all(|e| !e.deterministic && e.variant == "scalar_fast_nt")
    );

    if is_avx2_available() {
        let avx2_only = run_m2_bench(&M2BenchConfig {
            suite: M2Suite::PartitionDense,
            threads: Some(2),
            deterministic: M2DeterminismMode::True,
            backend: M2BackendMode::Avx2,
            smoke: true,
            ..M2BenchConfig::default()
        })
        .expect("partition-dense avx2 deterministic only");
        assert_eq!(avx2_only.partition_entries.len(), 6);
        assert!(
            avx2_only
                .partition_entries
                .iter()
                .all(|e| e.deterministic && e.backend == "avx2")
        );
    }
}

#[test]
fn m2_bench_json_and_markdown_report_roundtrip() {
    let tmp = TempDirGuard::new("m2_roundtrip");
    let json_path = tmp.path().join("m2_report.json");
    let md_path = tmp.path().join("m2_report.md");

    let report = run_m2_bench(&M2BenchConfig {
        suite: M2Suite::All,
        scale: M2Scale::Smoke,
        threads: Some(3),
        spin_iters: 128,
        deterministic: M2DeterminismMode::Both,
        backend: M2BackendMode::Both,
        smoke: true,
        perf_stat: false,
        pin_cpus: None,
    })
    .expect("m2 smoke run");

    write_json_file(&report, &json_path).expect("write m2 json");
    let md = render_m2_bench_markdown(&report);
    write_text_file(&md, &md_path).expect("write m2 markdown");

    let loaded: M2BenchReport =
        serde_json::from_str(&fs::read_to_string(&json_path).expect("read json"))
            .expect("deserialize m2 json");
    assert_eq!(loaded.arborsum_version, report.arborsum_version);
    assert_eq!(loaded.suite, report.suite);
    assert_eq!(loaded.scale, report.scale);
    assert_eq!(loaded.effective_threads, report.effective_threads);
    assert_eq!(loaded.topology, report.topology);
    assert_eq!(loaded.quantize_entries.len(), report.quantize_entries.len());
    assert_eq!(
        loaded.partition_entries.len(),
        report.partition_entries.len()
    );
    assert_eq!(loaded.speedups.len(), report.speedups.len());

    for (a, b) in loaded
        .quantize_entries
        .iter()
        .zip(report.quantize_entries.iter())
    {
        assert_eq!(a.benchmark, b.benchmark);
        assert_eq!(a.checksum_u64, b.checksum_u64);
        assert_eq!(a.quantized_memory_bytes, b.quantized_memory_bytes);
        assert_rel_close(
            a.compression_vs_f32,
            b.compression_vs_f32,
            "m2 compression_vs_f32",
        );
    }
    for (a, b) in loaded
        .partition_entries
        .iter()
        .zip(report.partition_entries.iter())
    {
        assert_eq!(a.workload, b.workload);
        assert_eq!(a.variant, b.variant);
        assert_eq!(a.ordered_checksum_u64, b.ordered_checksum_u64);
        assert_eq!(a.multiset_checksum_u64, b.multiset_checksum_u64);
        assert_rel_close(a.stats.median_ns, b.stats.median_ns, "m2 median_ns");
    }

    let md_back = fs::read_to_string(&md_path).expect("read markdown");
    assert!(md_back.contains("## Streaming Quantization Throughput"));
    assert!(md_back.contains("## Quantized Memory Footprint & Compression"));
    assert!(md_back.contains("## Sample Partitioning Throughput & Latency"));
    assert!(md_back.contains("## Speedup Ratios (AVX2 vs Scalar & Sparse vs Dense)"));
}

#[test]
fn m3_bench_cli_parses_all_options_and_emits_json_and_markdown() {
    let tmp = TempDirGuard::new("m3_cli");
    let json_path = tmp.path().join("reports/m3.json");
    let md_path = tmp.path().join("reports/m3.md");

    let output = Command::new(env!("CARGO_BIN_EXE_arborsum-bench"))
        .env_remove(ENV_LIGHTGBM_BIN)
        .env_remove(ENV_XGBOOST_BIN)
        .env("PATH", "")
        .args([
            "bench-m3",
            "--suite",
            "all",
            "--scale",
            "smoke",
            "--threads",
            "2",
            "--spin-iters",
            "64",
            "--backend",
            "both",
            "--n-estimators",
            "10",
            "--json-out",
        ])
        .arg(&json_path)
        .arg("--md-out")
        .arg(&md_path)
        .output()
        .expect("execute arborsum-bench bench-m3");

    assert!(
        output.status.success(),
        "bench-m3 CLI failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("valid utf8 stdout");
    assert!(stdout.contains("# ArborSum M3 Benchmark & C++ Parity Report"));
    assert!(stdout.contains("`hist_dense_contiguous_uniform`"));
    assert!(stdout.contains("`hist_dense_contiguous_heavy_dup`"));
    assert!(stdout.contains("`hist_dense_indexed_32k`"));
    assert!(stdout.contains("`hist_sparse_95pct`"));
    assert!(stdout.contains("`hist_sparse_99_5pct`"));
    assert!(stdout.contains("`hist_subtract_100f_x_256b`"));
    assert!(stdout.contains("`hist_merge_100f_x_256b`"));
    assert!(stdout.contains("`dense-regression`"));
    assert!(stdout.contains("`dense-binary`"));
    assert!(stdout.contains("`streaming-quant-panel`"));
    assert!(stdout.contains("`wide-sparse-efb`"));
    assert!(stdout.contains("`arborsum-leafwise`"));
    assert!(stdout.contains("## CPU Inference Latency & Zero-Alloc Batch Scaling"));

    let md_file = fs::read_to_string(&md_path).expect("read markdown output");
    assert_eq!(md_file, stdout);

    let json_text = fs::read_to_string(&json_path).expect("read json output");
    let report: M3BenchReport = serde_json::from_str(&json_text).expect("parse bench-m3 json");
    assert_eq!(report.suite, "all");
    assert_eq!(report.scale, "smoke");
    assert_eq!(report.requested_threads, Some(2));
    assert_eq!(report.effective_threads, 2);
    assert_eq!(report.spin_iters, 64);
    assert_eq!(report.backend_mode, "both");
    assert_eq!(report.avx2_available, is_avx2_available());
    assert!(report.smoke);
    assert_eq!(report.n_estimators, 10);
    assert!(!report.micro_kernels.is_empty());
    assert!(report.micro_kernels.iter().all(|m| m.bit_exact_verified));
    assert_eq!(report.oracle_parity.len(), M3_NUMERICAL_WORKLOADS.len());
    for wl in &report.oracle_parity {
        assert_eq!(wl.runs.len(), 4);
        assert!(matches!(
            wl.runs[0].outcome,
            M3OracleRunStatus::Completed(_)
        ));
        for skipped in &wl.runs[1..] {
            assert!(matches!(skipped.outcome, M3OracleRunStatus::Skipped { .. }));
        }
    }
    assert_eq!(report.inference_latency.len(), 1);
    assert_eq!(report.inference_latency[0].n_trees, 50);
    assert!(report.inference_latency[0].single_vs_batch_bit_exact);
    assert!(report.inference_latency[0].batch_1t_vs_nt_bit_exact);
}

#[test]
fn m3_bench_cli_and_config_reject_invalid_flags_without_clamping() {
    let output = Command::new(env!("CARGO_BIN_EXE_arborsum-bench"))
        .args([
            "bench-m3",
            "--suite",
            "micro-kernels",
            "--smoke",
            "--threads",
            "0",
        ])
        .output()
        .expect("execute arborsum-bench bench-m3 --threads 0");

    assert!(!output.status.success(), "--threads 0 must fail cleanly");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("arborsum-bench error") && stderr.contains("num_threads"),
        "unexpected stderr: {stderr}"
    );

    let base = M3BenchConfig {
        suite: M3Suite::MicroKernels,
        scale: M3Scale::Smoke,
        smoke: true,
        threads: Some(2),
        ..M3BenchConfig::default()
    };

    let err_zero = run_m3_bench_with_env(
        &M3BenchConfig {
            threads: Some(0),
            ..base.clone()
        },
        None,
        None,
        Some(OsStr::new("")),
    )
    .expect_err("threads=0 must fail");
    assert!(matches!(
        err_zero,
        ArborError::InvalidConfig {
            field: "num_threads",
            ..
        }
    ));

    let err_too_many = run_m3_bench_with_env(
        &M3BenchConfig {
            threads: Some(MAX_POOL_THREADS + 1),
            ..base.clone()
        },
        None,
        None,
        Some(OsStr::new("")),
    )
    .expect_err("threads > MAX_POOL_THREADS must fail");
    assert!(matches!(
        err_too_many,
        ArborError::InvalidConfig {
            field: "num_threads",
            ..
        }
    ));

    let err_pin = run_m3_bench_with_env(
        &M3BenchConfig {
            pin_cpus: Some("7-2".to_string()),
            ..base.clone()
        },
        None,
        None,
        Some(OsStr::new("")),
    )
    .expect_err("reversed pin_cpus must fail");
    assert!(matches!(
        err_pin,
        ArborError::InvalidConfig {
            field: "pin_cpus",
            ..
        }
    ));

    for (bad_cfg, expected_field) in [
        (
            M3BenchConfig {
                n_estimators: 0,
                ..base.clone()
            },
            "n_estimators",
        ),
        (
            M3BenchConfig {
                learning_rate: f64::NAN,
                ..base.clone()
            },
            "learning_rate",
        ),
        (
            M3BenchConfig {
                num_leaves: 1,
                ..base.clone()
            },
            "num_leaves",
        ),
        (
            M3BenchConfig {
                max_bin: 1,
                ..base.clone()
            },
            "max_bin",
        ),
        (
            M3BenchConfig {
                max_depth: Some(0),
                ..base.clone()
            },
            "max_depth",
        ),
        (
            M3BenchConfig {
                min_child_samples: 0,
                ..base.clone()
            },
            "min_child_samples",
        ),
        (
            M3BenchConfig {
                min_child_weight: -0.1,
                ..base.clone()
            },
            "min_child_weight",
        ),
        (
            M3BenchConfig {
                train_fraction: 1.0,
                ..base.clone()
            },
            "train_fraction",
        ),
        (
            M3BenchConfig {
                suite: M3Suite::OracleParity,
                workloads: Vec::new(),
                ..base.clone()
            },
            "workloads",
        ),
        (
            M3BenchConfig {
                suite: M3Suite::OracleParity,
                workloads: vec![WorkloadKind::CategoricalRich],
                ..base.clone()
            },
            "workloads",
        ),
        (
            M3BenchConfig {
                suite: M3Suite::OracleParity,
                require_oracles: true,
                ..base
            },
            "require_oracles",
        ),
    ] {
        let err = run_m3_bench_with_env(&bad_cfg, None, None, Some(OsStr::new("")))
            .expect_err("invalid M3 config must fail");
        match err {
            ArborError::InvalidConfig { field, .. } => assert_eq!(field, expected_field),
            other => panic!("expected InvalidConfig({expected_field}), got {other:?}"),
        }
    }
}

#[test]
fn m3_bench_micro_kernels_scalar_vs_avx2_and_sparse_vs_dense_bit_exact() {
    let report = run_m3_bench_with_env(
        &M3BenchConfig {
            suite: M3Suite::MicroKernels,
            scale: M3Scale::Smoke,
            smoke: true,
            threads: Some(2),
            backend: M3BackendMode::Both,
            ..M3BenchConfig::default()
        },
        None,
        None,
        Some(OsStr::new("")),
    )
    .expect("m3 micro-kernels smoke run");

    assert!(report.oracle_parity.is_empty());
    assert!(report.inference_latency.is_empty());

    let expected_benchmarks = [
        "hist_dense_contiguous_uniform",
        "hist_dense_contiguous_heavy_dup",
        "hist_dense_indexed_32k",
        "hist_sparse_95pct",
        "hist_sparse_99_5pct",
        "hist_subtract_100f_x_256b",
        "hist_merge_100f_x_256b",
    ];
    for bench in expected_benchmarks {
        let matching: Vec<_> = report
            .micro_kernels
            .iter()
            .filter(|e| e.benchmark == bench)
            .collect();
        assert!(!matching.is_empty(), "missing benchmark '{bench}'");
        let ref_csum = matching[0].checksum_u64;
        for entry in &matching {
            assert!(entry.bit_exact_verified);
            assert_eq!(entry.checksum_u64, ref_csum, "0-ULP divergence on {bench}");
            assert_eq!(entry.checksum_hex, format!("0x{:016x}", entry.checksum_u64));
            assert!(entry.stats.min_ns.is_finite() && entry.stats.min_ns >= 0.0);
            assert!(entry.stats.median_ns >= entry.stats.min_ns);
            assert!(entry.stats.p95_ns <= entry.stats.max_ns);
            assert!(
                entry.throughput_m_items_per_sec.is_finite()
                    && entry.throughput_m_items_per_sec > 0.0
            );
            assert!(entry.throughput_gb_per_sec.is_finite() && entry.throughput_gb_per_sec > 0.0);
        }
    }

    if is_avx2_available() {
        for bench in [
            "hist_dense_contiguous_uniform",
            "hist_dense_contiguous_heavy_dup",
            "hist_dense_indexed_32k",
            "hist_subtract_100f_x_256b",
            "hist_merge_100f_x_256b",
        ] {
            assert!(report.micro_kernel_speedups.iter().any(|s| {
                s.benchmark == bench
                    && s.baseline_variant == "scalar"
                    && s.optimized_variant == "avx2"
                    && s.median_speedup_ratio.is_finite()
                    && s.median_speedup_ratio > 0.0
            }));
        }
    }
    for bench in ["hist_sparse_95pct", "hist_sparse_99_5pct"] {
        assert!(report.micro_kernel_speedups.iter().any(|s| {
            s.benchmark == bench
                && s.baseline_variant == "dense_u8_scalar"
                && s.optimized_variant == "sparse_u8"
                && s.median_speedup_ratio.is_finite()
                && s.median_speedup_ratio > 0.0
        }));
    }
}

#[cfg(unix)]
#[test]
fn m3_bench_oracle_parity_with_mock_oracles_and_depthwise_computes_metrics_and_parity() {
    let tmp = TempDirGuard::new("m3_mock_oracles");
    let work_dir = tmp.path().join("work");

    let mock_lgb_script = r#"#!/bin/sh
set -eu
task=""
data=""
out_model=""
in_model=""
out_result=""
objective=""
mode="col"

for arg in "$@"; do
  case "$arg" in
    task=*) task="${arg#task=}" ;;
    data=*) data="${arg#data=}" ;;
    output_model=*) out_model="${arg#output_model=}" ;;
    input_model=*) in_model="${arg#input_model=}" ;;
    output_result=*) out_result="${arg#output_result=}" ;;
    objective=*) objective="${arg#objective=}" ;;
    force_row_wise=true) mode="row" ;;
    force_col_wise=true) mode="col" ;;
  esac
done

if [ "$task" = "train" ]; then
  printf '%s %s\n' "$objective" "$mode" > "$out_model"
  exit 0
fi

if [ "$task" = "predict" ]; then
  read -r obj m < "$in_model"
  awk -F, -v obj="$obj" -v m="$m" '
    {
      if (obj == "binary") {
        p = ($1 > 0.5) ? 0.80 : 0.20
        if (m == "row") p = p + 0.001
        printf "%.12f\n", p
      } else {
        v = $1 * 0.95
        if (m == "row") v = v + 0.002
        printf "%.12f\n", v
      }
    }
  ' "$data" > "$out_result"
  exit 0
fi

exit 2
"#;

    let mock_xgb_script = r#"#!/bin/sh
set -eu
train_csv=""
test_csv=""
pred_out=""
metrics_out=""
objective=""
n_est="10"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --train-csv) train_csv="$2"; shift 2 ;;
    --test-csv) test_csv="$2"; shift 2 ;;
    --pred-out) pred_out="$2"; shift 2 ;;
    --metrics-json-out) metrics_out="$2"; shift 2 ;;
    --objective) objective="$2"; shift 2 ;;
    --n-estimators) n_est="$2"; shift 2 ;;
    *) shift 2 ;;
  esac
done

n_train=$(wc -l < "$train_csv")
n_test=$(wc -l < "$test_csv")

awk -F, -v obj="$objective" '
  {
    if (obj == "binary:logistic") {
      p = ($1 > 0.5) ? 0.78 : 0.22
      printf "%.12f\n", p
    } else {
      printf "%.12f\n", ($1 * 0.94 + 0.01)
    }
  }
' "$test_csv" > "$pred_out"

cat > "$metrics_out" <<EOF
{
  "xgboost_version": "3.5.0",
  "n_train": $n_train,
  "n_test": $n_test,
  "n_features": 24,
  "n_estimators": $n_est,
  "csv_parse_ms": 0.80,
  "dmatrix_init_ms": 0.60,
  "iter0_ms": 1.50,
  "iter1_to_n_ms": 4.20,
  "train_wall_ms": 5.70,
  "predict_wall_ms": 0.30,
  "peak_rss_kb": 14336
}
EOF
"#;

    let mock_lgb = write_executable_script(tmp.path(), "mock_m3_lgb", mock_lgb_script);
    let mock_xgb = write_executable_script(tmp.path(), "mock_m3_xgb", mock_xgb_script);

    let cfg = M3BenchConfig {
        suite: M3Suite::OracleParity,
        scale: M3Scale::Smoke,
        workloads: vec![WorkloadKind::DenseRegression, WorkloadKind::DenseBinary],
        seed: 42,
        threads: Some(2),
        n_estimators: 25,
        include_depthwise: true,
        smoke: true,
        work_dir: Some(work_dir),
        require_oracles: true,
        ..M3BenchConfig::default()
    };

    let report = run_m3_bench_with_env(
        &cfg,
        Some(mock_lgb.as_os_str()),
        Some(mock_xgb.as_os_str()),
        Some(OsStr::new("")),
    )
    .expect("m3 oracle-parity mock run");

    assert!(report.micro_kernels.is_empty());
    assert!(report.inference_latency.is_empty());
    assert_eq!(report.oracle_parity.len(), 2);

    for wl in &report.oracle_parity {
        assert_eq!(wl.runs.len(), 6);
        assert_eq!(wl.parity.len(), 8);
        for run in &wl.runs {
            match &run.outcome {
                M3OracleRunStatus::Completed(m) => {
                    assert!(m.train_total_ms.is_finite() && m.train_total_ms >= 0.0);
                    assert!(m.predict_ms.is_finite() && m.predict_ms >= 0.0);
                    if matches!(
                        run.engine,
                        M3OracleEngine::ArborsumLeafwise | M3OracleEngine::ArborsumDepthwise
                    ) {
                        let q = m.quantize_ms.expect("quantize_ms");
                        let b = m.boost_ms.expect("boost_ms");
                        assert!((m.train_total_ms - (q + b)).abs() < 1e-12);
                        assert_eq!(m.num_trees, Some(25));
                        assert!(m.total_leaves.is_some_and(|l| l >= 25));
                        assert!(m.quantized_memory_bytes.is_some_and(|b| b > 0));
                        assert_eq!(m.determinism_1t_vs_nt_verified, Some(true));
                        assert_eq!(m.determinism_checked_trees, Some(25));
                    }
                }
                M3OracleRunStatus::Skipped { reason } => panic!("unexpected skip: {reason}"),
            }
        }

        // Verify ArborSum vs C++ oracle parity pairs exist and contain finite diagnostics.
        assert!(wl.parity.iter().any(|p| {
            p.lhs_engine == M3OracleEngine::ArborsumLeafwise
                && p.rhs_engine == M3OracleEngine::LightgbmCol
                && p.metrics.pearson_r.is_finite()
                && p.metrics.spearman_rho.is_finite()
        }));
        assert!(wl.parity.iter().any(|p| {
            p.lhs_engine == M3OracleEngine::ArborsumDepthwise
                && p.rhs_engine == M3OracleEngine::XgboostDepthwise
        }));
    }

    // Check held-out ground-truth quality on both regression and binary workloads.
    let reg_arbor = &report.oracle_parity[0].runs[0];
    match &reg_arbor.outcome {
        M3OracleRunStatus::Completed(m) => match &m.eval {
            GroundTruthEval::Regression(r) => {
                assert!(r.rmse.is_finite() && r.rmse < r.null_rmse);
                assert!(r.r2 > 0.4, "expected positive R2, got {}", r.r2);
            }
            GroundTruthEval::Binary(_) => panic!("expected regression eval"),
        },
        M3OracleRunStatus::Skipped { .. } => panic!("arborsum cannot be skipped"),
    }

    let bin_arbor = &report.oracle_parity[1].runs[0];
    match &bin_arbor.outcome {
        M3OracleRunStatus::Completed(m) => match &m.eval {
            GroundTruthEval::Binary(b) => {
                assert!(b.logloss.is_finite() && b.logloss < 0.65);
                assert!(b.accuracy > 0.65);
            }
            GroundTruthEval::Regression(_) => panic!("expected binary eval"),
        },
        M3OracleRunStatus::Skipped { .. } => panic!("arborsum cannot be skipped"),
    }

    let md = render_m3_bench_markdown(&report);
    assert!(md.contains("## End-to-End GBDT & C++ Oracle Quality, Timing & Peak RSS"));
    assert!(md.contains("## Cross-Engine Numerical Parity"));
    assert!(md.contains("`arborsum-leafwise` vs `lightgbm-col`"));
    assert!(md.contains("`arborsum-depthwise` vs `xgboost-depthwise`"));
}

#[test]
fn m3_bench_inference_latency_verifies_single_vs_batch_and_1t_vs_nt_bit_exact() {
    let report_1t = run_m3_bench_with_env(
        &M3BenchConfig {
            suite: M3Suite::InferenceLatency,
            scale: M3Scale::Smoke,
            smoke: true,
            threads: Some(1),
            ..M3BenchConfig::default()
        },
        None,
        None,
        Some(OsStr::new("")),
    )
    .expect("m3 inference 1T smoke");

    let report_3t = run_m3_bench_with_env(
        &M3BenchConfig {
            suite: M3Suite::InferenceLatency,
            scale: M3Scale::Smoke,
            smoke: true,
            threads: Some(3),
            ..M3BenchConfig::default()
        },
        None,
        None,
        Some(OsStr::new("")),
    )
    .expect("m3 inference 3T smoke");

    assert_eq!(report_1t.inference_latency.len(), 1);
    assert_eq!(report_3t.inference_latency.len(), 1);
    let i1 = &report_1t.inference_latency[0];
    let i3 = &report_3t.inference_latency[0];

    assert_eq!(i1.n_trees, 50);
    assert_eq!(i3.n_trees, 50);
    assert_eq!(i1.checksum_u64, i3.checksum_u64);
    assert_eq!(i3.checksum_hex, format!("0x{:016x}", i3.checksum_u64));
    assert!(i3.single_vs_batch_bit_exact);
    assert!(i3.batch_1t_vs_nt_bit_exact);
    assert!(i3.single_f32_stats.min_ns <= i3.single_f32_stats.median_ns);
    assert!(i3.single_f32_stats.p95_ns <= i3.single_f32_stats.p99_ns);
    assert!(i3.single_f32_stats.p99_ns <= i3.single_f32_stats.max_ns);
    assert!(i3.single_f64_stats.median_ns.is_finite() && i3.single_f64_stats.median_ns >= 0.0);
    assert!(i3.batch_1t_mrows_per_sec.is_finite() && i3.batch_1t_mrows_per_sec > 0.0);
    assert!(i3.batch_nt_mrows_per_sec.is_finite() && i3.batch_nt_mrows_per_sec > 0.0);
    assert!(i3.batch_scaling_speedup.is_finite() && i3.batch_scaling_speedup > 0.0);
}

#[test]
fn m3_bench_backend_filters_and_perf_worker_execution() {
    let scalar_only = run_m3_bench_with_env(
        &M3BenchConfig {
            suite: M3Suite::MicroKernels,
            scale: M3Scale::Smoke,
            smoke: true,
            threads: Some(2),
            backend: M3BackendMode::Scalar,
            ..M3BenchConfig::default()
        },
        None,
        None,
        Some(OsStr::new("")),
    )
    .expect("scalar-only micro-kernels");
    assert!(!scalar_only.micro_kernels.is_empty());
    assert!(
        scalar_only
            .micro_kernels
            .iter()
            .all(|e| e.backend != "avx2")
    );

    if is_avx2_available() {
        let avx2_only = run_m3_bench_with_env(
            &M3BenchConfig {
                suite: M3Suite::MicroKernels,
                scale: M3Scale::Smoke,
                smoke: true,
                threads: Some(2),
                backend: M3BackendMode::Avx2,
                ..M3BenchConfig::default()
            },
            None,
            None,
            Some(OsStr::new("")),
        )
        .expect("avx2-only micro-kernels");
        assert!(!avx2_only.micro_kernels.is_empty());
        assert!(
            avx2_only
                .micro_kernels
                .iter()
                .all(|e| e.backend != "scalar")
        );
    }

    let worker_cfg = M3BenchConfig {
        scale: M3Scale::Smoke,
        smoke: true,
        threads: Some(2),
        n_estimators: 5,
        ..M3BenchConfig::default()
    };
    run_m3_perf_worker(&worker_cfg, "micro:hist_dense_contiguous_uniform:scalar")
        .expect("micro perf-worker scalar");
    run_m3_perf_worker(&worker_cfg, "micro:hist_subtract_100f_x_256b:scalar")
        .expect("micro subtract perf-worker scalar");
    run_m3_perf_worker(&worker_cfg, "oracle:dense-regression:arborsum-leafwise")
        .expect("oracle perf-worker leafwise");

    assert!(run_m3_perf_worker(&worker_cfg, "bad_spec").is_err());
    assert!(run_m3_perf_worker(&worker_cfg, "micro:unknown:scalar").is_err());
    assert!(run_m3_perf_worker(&worker_cfg, "oracle:dense-regression:unknown").is_err());
}

#[test]
fn m3_bench_json_and_markdown_full_report_roundtrip() {
    let tmp = TempDirGuard::new("m3_roundtrip");
    let json_path = tmp.path().join("m3_report.json");
    let md_path = tmp.path().join("m3_report.md");

    let report = run_m3_bench_with_env(
        &M3BenchConfig {
            suite: M3Suite::All,
            scale: M3Scale::Smoke,
            smoke: true,
            threads: None,
            n_estimators: 12,
            ..M3BenchConfig::default()
        },
        None,
        None,
        Some(OsStr::new("")),
    )
    .expect("m3 full smoke run");

    assert_eq!(report.requested_threads, None);
    assert_eq!(
        report.effective_threads,
        report.topology.default_num_threads
    );

    write_json_file(&report, &json_path).expect("write m3 json");
    let md = render_m3_bench_markdown(&report);
    write_text_file(&md, &md_path).expect("write m3 markdown");

    let loaded: M3BenchReport =
        serde_json::from_str(&fs::read_to_string(&json_path).expect("read json"))
            .expect("deserialize m3 json");
    assert_eq!(loaded.arborsum_version, report.arborsum_version);
    assert_eq!(loaded.suite, report.suite);
    assert_eq!(loaded.scale, report.scale);
    assert_eq!(loaded.effective_threads, report.effective_threads);
    assert_eq!(loaded.topology, report.topology);
    assert_eq!(loaded.micro_kernels.len(), report.micro_kernels.len());
    assert_eq!(
        loaded.micro_kernel_speedups.len(),
        report.micro_kernel_speedups.len()
    );
    assert_eq!(loaded.oracle_parity.len(), report.oracle_parity.len());
    assert_eq!(
        loaded.inference_latency.len(),
        report.inference_latency.len()
    );

    for (a, b) in loaded.micro_kernels.iter().zip(report.micro_kernels.iter()) {
        assert_eq!(a.benchmark, b.benchmark);
        assert_eq!(a.variant, b.variant);
        assert_eq!(a.checksum_u64, b.checksum_u64);
        assert_rel_close(a.stats.median_ns, b.stats.median_ns, "m3 median_ns");
    }
    for (a, b) in loaded
        .inference_latency
        .iter()
        .zip(report.inference_latency.iter())
    {
        assert_eq!(a.n_trees, b.n_trees);
        assert_eq!(a.checksum_u64, b.checksum_u64);
        assert_rel_close(
            a.batch_nt_mrows_per_sec,
            b.batch_nt_mrows_per_sec,
            "m3 batch_nt_mrows_per_sec",
        );
    }

    let md_back = fs::read_to_string(&md_path).expect("read markdown");
    assert!(md_back.contains("## Histogram Micro-Kernels (Scalar vs AVX2 & Sparse vs Dense)"));
    assert!(md_back.contains("## Micro-Kernel Speedup Ratios"));
    assert!(md_back.contains("## End-to-End GBDT & C++ Oracle Quality, Timing & Peak RSS"));
    assert!(md_back.contains("## CPU Inference Latency & Zero-Alloc Batch Scaling"));
}

#[test]
fn m4_bench_cli_smoke_emits_valid_json_and_markdown() {
    let tmp = TempDirGuard::new("m4_cli_smoke");
    let json_path = tmp.path().join("reports/m4.json");
    let md_path = tmp.path().join("reports/m4.md");

    let output = Command::new(env!("CARGO_BIN_EXE_arborsum-bench"))
        .env_remove(ENV_LIGHTGBM_BIN)
        .env_remove(ENV_XGBOOST_BIN)
        .env("PATH", "")
        .args([
            "bench-m4",
            "--suite",
            "all",
            "--threads",
            "2",
            "--repeats",
            "1",
            "--smoke",
            "--json-out",
        ])
        .arg(&json_path)
        .arg("--md-out")
        .arg(&md_path)
        .output()
        .expect("execute arborsum-bench bench-m4");

    assert!(
        output.status.success(),
        "bench-m4 CLI smoke failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("valid utf8 stdout");
    assert!(stdout.contains("# ArborSum M4 Compression, Mode-Switching & C++ Parity Report"));
    assert!(stdout.contains("## Storage Footprint Compression (`DenseU4` & `DenseU16`)"));
    assert!(stdout.contains("## Compression Histogram Micro-Kernels (`DenseU4` & `DenseU16`)"));
    assert!(stdout.contains("## `DataPartition` `DenseU4` & M4 Tuning Benchmarks"));
    assert!(stdout.contains("## Exclusive Feature Bundling (`WideSparseEfb`"));
    assert!(
        stdout.contains("## Col-Wise vs Row-Wise (`RowMajorMultiValBin`) Cost-Model Crossover")
    );
    assert!(stdout.contains("## Mode-Switching `WideSparseEfb`"));
    assert!(stdout.contains("## Flagship M4 Workloads vs Native C++ LightGBM & XGBoost"));

    let md_file = fs::read_to_string(&md_path).expect("read m4 markdown output");
    assert_eq!(md_file, stdout);

    let json_text = fs::read_to_string(&json_path).expect("read m4 json output");
    let report: M4BenchReport = serde_json::from_str(&json_text).expect("parse bench-m4 json");
    assert_eq!(report.suite, "all");
    assert_eq!(report.scale, "smoke");
    assert_eq!(report.requested_threads, Some(2));
    assert_eq!(report.effective_threads, 2);
    assert_eq!(report.requested_repeats, Some(1));
    assert_eq!(report.effective_repeats, 1);
    assert!(report.smoke);
    assert_eq!(report.avx2_available, is_avx2_available());

    // Suite 1: storage footprints, kernels, partitions, EFB
    assert_eq!(report.storage_footprints.len(), 4);
    assert!(
        report
            .storage_footprints
            .iter()
            .all(|s| s.quantizer_layout_verified && s.compression_ratio >= 2.0)
    );
    let u4_fp = report
        .storage_footprints
        .iter()
        .find(|s| s.benchmark == "dense_u4_vs_dense_u8")
        .expect("dense_u4_vs_dense_u8 footprint");
    assert!((u4_fp.compact_bytes_per_row - 0.5).abs() < 1e-12);
    assert!((u4_fp.baseline_bytes_per_row - 1.0).abs() < 1e-12);
    assert!((u4_fp.compression_ratio - 2.0).abs() < 1e-12);

    assert!(!report.histogram_kernels.is_empty());
    assert!(
        report
            .histogram_kernels
            .iter()
            .all(|k| k.bit_exact_verified)
    );
    assert!(!report.partition_kernels.is_empty());
    assert!(
        report
            .partition_kernels
            .iter()
            .all(|p| p.bit_exact_verified)
    );

    let efb = report.efb_compression.as_ref().expect("efb_compression");
    assert!(efb.lossless_num_bundles >= 1);
    assert!(efb.lossy_num_bundles >= 1);
    assert!(efb.efb_lossy_exec_groups < efb.unbundled_exec_groups);
    assert!(efb.lossless_train_predict_bit_exact);
    assert_eq!(efb.lossless_max_abs_pred_diff, 0.0);

    // Suite 2: mode switching sweep + wide sparse Auto==ColWise
    assert_eq!(report.mode_switching_sweep.len(), 3);
    for entry in &report.mode_switching_sweep {
        assert!(entry.auto_cost_model_verified);
        assert!(entry.bit_exact_all_modes_and_threads);
        assert_eq!(entry.col_wise_row_major_bytes, 0);
        assert!(entry.row_wise_row_major_bytes > 0);
        if entry.n_features <= 8 {
            assert!(entry.auto_has_row_major_bin);
            assert!(entry.auto_row_major_bytes > 0);
        } else {
            assert!(!entry.auto_has_row_major_bin);
            assert_eq!(entry.auto_row_major_bytes, 0);
        }
    }
    let ws = report
        .mode_switching_wide_sparse
        .as_ref()
        .expect("mode_switching_wide_sparse");
    assert!(ws.auto_zero_row_major_verified);
    assert!(ws.lossless_bit_exact_verified);
    assert_eq!(ws.unbundled_row_major_bytes, 0);
    assert_eq!(ws.efb_lossless_row_major_bytes, 0);
    assert_eq!(ws.efb_lossy_row_major_bytes, 0);

    // Suite 3: oracle parity graceful skips when C++ binaries absent
    assert_eq!(report.oracle_parity.len(), M4OracleWorkload::ALL.len());
    for wl in &report.oracle_parity {
        assert!(wl.internal_bit_exact_verified);
        for run in &wl.runs {
            let is_arborsum = matches!(
                run.engine,
                M4OracleEngine::ArborsumAuto
                    | M4OracleEngine::ArborsumColwise
                    | M4OracleEngine::ArborsumUnbundled
                    | M4OracleEngine::ArborsumEfbLossless
                    | M4OracleEngine::ArborsumEfbLossy
            );
            if is_arborsum {
                assert!(matches!(run.outcome, M4OracleRunStatus::Completed(_)));
            } else {
                assert!(matches!(run.outcome, M4OracleRunStatus::Skipped { .. }));
            }
        }
    }
}

#[test]
fn m4_bench_cli_and_config_reject_invalid_flags_without_clamping() {
    // CLI non-clamping rejections (`--threads 0`, `--repeats 0`, unknown suite, unknown flag)
    for (args, expected_substr) in [
        (
            vec![
                "bench-m4",
                "--suite",
                "compression-kernels",
                "--smoke",
                "--threads",
                "0",
            ],
            "num_threads",
        ),
        (
            vec![
                "bench-m4",
                "--suite",
                "compression-kernels",
                "--smoke",
                "--repeats",
                "0",
            ],
            "repeats",
        ),
        (
            vec!["bench-m4", "--suite", "unknown-suite", "--smoke"],
            "unknown-suite",
        ),
        (
            vec!["bench-m4", "--suite", "all", "--unknown-flag"],
            "--unknown-flag",
        ),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_arborsum-bench"))
            .args(&args)
            .output()
            .expect("execute arborsum-bench bench-m4 invalid args");
        assert!(
            !output.status.success(),
            "expected failure for args {args:?}, got exit 0"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(expected_substr),
            "expected '{expected_substr}' in stderr for {args:?}, got: {stderr}"
        );
    }

    let base = M4BenchConfig {
        suite: M4Suite::CompressionKernels,
        scale: M4Scale::Smoke,
        smoke: true,
        threads: Some(2),
        repeats: Some(1),
        ..M4BenchConfig::default()
    };

    for (bad_cfg, expected_field) in [
        (
            M4BenchConfig {
                threads: Some(0),
                ..base.clone()
            },
            "num_threads",
        ),
        (
            M4BenchConfig {
                threads: Some(MAX_POOL_THREADS + 1),
                ..base.clone()
            },
            "num_threads",
        ),
        (
            M4BenchConfig {
                repeats: Some(0),
                ..base.clone()
            },
            "repeats",
        ),
        (
            M4BenchConfig {
                n_estimators: Some(0),
                ..base.clone()
            },
            "n_estimators",
        ),
        (
            M4BenchConfig {
                learning_rate: 0.0,
                ..base.clone()
            },
            "learning_rate",
        ),
        (
            M4BenchConfig {
                learning_rate: f64::NAN,
                ..base.clone()
            },
            "learning_rate",
        ),
        (
            M4BenchConfig {
                num_leaves: 1,
                ..base.clone()
            },
            "num_leaves",
        ),
        (
            M4BenchConfig {
                train_fraction: 1.0,
                ..base.clone()
            },
            "train_fraction",
        ),
        (
            M4BenchConfig {
                pin_cpus: Some("6-2".to_string()),
                ..base.clone()
            },
            "pin_cpus",
        ),
        (
            M4BenchConfig {
                suite: M4Suite::OracleParity,
                workloads: Vec::new(),
                ..base.clone()
            },
            "workloads",
        ),
        (
            M4BenchConfig {
                suite: M4Suite::OracleParity,
                require_oracles: true,
                ..base
            },
            "require_oracles",
        ),
    ] {
        let err = run_m4_bench_with_env(&bad_cfg, None, None, Some(OsStr::new("")))
            .expect_err("invalid M4 config must fail");
        match err {
            ArborError::InvalidConfig { field, .. } => assert_eq!(field, expected_field),
            other => panic!("expected InvalidConfig({expected_field}), got {other:?}"),
        }
    }
}

#[test]
fn m4_bench_compression_kernels_zero_ulp_parity_and_backend_filters() {
    let report = run_m4_bench_with_env(
        &M4BenchConfig {
            suite: M4Suite::CompressionKernels,
            scale: M4Scale::Smoke,
            smoke: true,
            threads: Some(2),
            repeats: Some(1),
            backend: M4BackendMode::Both,
            ..M4BenchConfig::default()
        },
        None,
        None,
        Some(OsStr::new("")),
    )
    .expect("m4 compression-kernels smoke");

    assert!(report.mode_switching_sweep.is_empty());
    assert!(report.mode_switching_wide_sparse.is_none());
    assert!(report.oracle_parity.is_empty());

    // Every histogram benchmark must match to 0 ULPs across all variants (DenseU4 == DenseU8, Scalar == Avx2).
    for bench in [
        "hist_dense_u4_contiguous",
        "hist_dense_u4_indexed_250k",
        "hist_dense_u4_indexed_32k",
        "hist_dense_u16_384_contiguous",
        "hist_dense_u16_384_indexed",
        "hist_dense_u16_2048_contiguous",
        "hist_dense_u16_2048_indexed",
    ] {
        let entries: Vec<_> = report
            .histogram_kernels
            .iter()
            .filter(|e| e.benchmark == bench)
            .collect();
        assert!(!entries.is_empty(), "missing histogram benchmark {bench}");
        let ref_csum = entries[0].checksum_u64;
        for e in &entries {
            assert!(e.bit_exact_verified);
            assert_eq!(e.checksum_u64, ref_csum, "0-ULP mismatch on {bench}");
            assert!(e.throughput_mrows_per_sec.is_finite() && e.throughput_mrows_per_sec > 0.0);
        }
    }

    // Every partition benchmark must match exact ordered checksums across Scalar/AVX2 and 1T/NT.
    for bench in [
        "partition_dense_u4_1m",
        "partition_dense_u4_scattered_leaf_32k",
        "partition_dense_u8_scattered_leaf_32k",
        "partition_sparse_95_active",
        "partition_sparse_999_active",
        "partition_sparse_999_omitted_leaf_64k",
    ] {
        let entries: Vec<_> = report
            .partition_kernels
            .iter()
            .filter(|e| e.benchmark == bench)
            .collect();
        assert!(!entries.is_empty(), "missing partition benchmark {bench}");
        let ref_csum = entries[0].ordered_checksum_u64;
        for e in &entries {
            assert!(e.bit_exact_verified);
            assert_eq!(
                e.ordered_checksum_u64, ref_csum,
                "ordered index checksum mismatch on {bench}"
            );
            assert_eq!(e.left_count + e.right_count, e.leaf_rows);
        }
    }

    assert!(!report.partition_tuning_checks.is_empty());

    // Scalar-only filter must omit AVX2 entries.
    let scalar_only = run_m4_bench_with_env(
        &M4BenchConfig {
            suite: M4Suite::CompressionKernels,
            scale: M4Scale::Smoke,
            smoke: true,
            threads: Some(2),
            repeats: Some(1),
            backend: M4BackendMode::Scalar,
            ..M4BenchConfig::default()
        },
        None,
        None,
        Some(OsStr::new("")),
    )
    .expect("m4 compression-kernels scalar-only");
    assert!(
        scalar_only
            .histogram_kernels
            .iter()
            .all(|k| k.backend == "scalar")
    );
    assert!(
        scalar_only
            .partition_kernels
            .iter()
            .all(|p| p.backend == "scalar")
    );
}

#[test]
fn m4_bench_mode_switching_cost_model_and_bit_exact_1t_vs_nt() {
    let report_1t = run_m4_bench_with_env(
        &M4BenchConfig {
            suite: M4Suite::ModeSwitching,
            scale: M4Scale::Smoke,
            smoke: true,
            threads: Some(1),
            repeats: Some(1),
            ..M4BenchConfig::default()
        },
        None,
        None,
        Some(OsStr::new("")),
    )
    .expect("m4 mode-switching 1T");

    let report_3t = run_m4_bench_with_env(
        &M4BenchConfig {
            suite: M4Suite::ModeSwitching,
            scale: M4Scale::Smoke,
            smoke: true,
            threads: Some(3),
            repeats: Some(1),
            ..M4BenchConfig::default()
        },
        None,
        None,
        Some(OsStr::new("")),
    )
    .expect("m4 mode-switching 3T");

    assert_eq!(report_1t.mode_switching_sweep.len(), 3);
    assert_eq!(report_3t.mode_switching_sweep.len(), 3);

    // On 1T, Auto never materializes RowMajorMultiValBin (0 B).
    for e1 in &report_1t.mode_switching_sweep {
        assert!(!e1.auto_has_row_major_bin);
        assert_eq!(e1.auto_row_major_bytes, 0);
        assert!(e1.auto_cost_model_verified);
        assert!(e1.bit_exact_all_modes_and_threads);
    }

    // On 3T, Auto materializes RowMajorMultiValBin for F=4 (<= 48 KiB L1d) and allocates 0 B
    // for F in {16, 64}; every feature count produces the exact same 0-ULP checksum as 1T!
    for (e1, e3) in report_1t
        .mode_switching_sweep
        .iter()
        .zip(report_3t.mode_switching_sweep.iter())
    {
        assert_eq!(e1.n_features, e3.n_features);
        assert_eq!(
            e1.checksum_u64, e3.checksum_u64,
            "1T vs 3T 0-ULP divergence at F={}",
            e1.n_features
        );
        assert!(e3.auto_cost_model_verified);
        assert!(e3.bit_exact_all_modes_and_threads);
        if e3.n_features <= 8 {
            assert!(e3.auto_has_row_major_bin);
            assert!(e3.auto_row_major_bytes > 0);
        } else {
            assert!(!e3.auto_has_row_major_bin);
            assert_eq!(e3.auto_row_major_bytes, 0);
        }
    }

    let ws3 = report_3t
        .mode_switching_wide_sparse
        .as_ref()
        .expect("wide sparse mode-switching");
    assert!(ws3.auto_zero_row_major_verified);
    assert!(ws3.lossless_bit_exact_verified);
    assert!(ws3.lossy_num_bundles >= 1);
    assert!(ws3.efb_lossy_exec_groups < ws3.unbundled_exec_groups);
}

#[cfg(unix)]
#[test]
fn m4_bench_oracle_parity_mock_oracles_perf_workers_and_json_roundtrip() {
    let tmp = TempDirGuard::new("m4_mock_oracles");
    let work_dir = tmp.path().join("work");
    let json_path = tmp.path().join("m4_oracle.json");
    let md_path = tmp.path().join("m4_oracle.md");

    let mock_lgb_script = r#"#!/bin/sh
set -eu
task=""
data=""
out_model=""
in_model=""
out_result=""
mode="col"
bundle="true"

for arg in "$@"; do
  case "$arg" in
    task=*) task="${arg#task=}" ;;
    data=*) data="${arg#data=}" ;;
    output_model=*) out_model="${arg#output_model=}" ;;
    input_model=*) in_model="${arg#input_model=}" ;;
    output_result=*) out_result="${arg#output_result=}" ;;
    force_row_wise=true) mode="row" ;;
    force_col_wise=true) mode="col" ;;
    enable_bundle=*) bundle="${arg#enable_bundle=}" ;;
  esac
done

if [ "$task" = "train" ]; then
  printf '%s %s\n' "$mode" "$bundle" > "$out_model"
  exit 0
fi

if [ "$task" = "predict" ]; then
  read -r m b < "$in_model"
  awk -F, -v m="$m" -v b="$b" '
    {
      v = $1 * 0.92
      if (m == "row") v = v + 0.002
      if (b == "false") v = v - 0.001
      printf "%.12f\n", v
    }
  ' "$data" > "$out_result"
  exit 0
fi

exit 2
"#;

    let mock_xgb_script = r#"#!/bin/sh
set -eu
train_csv=""
test_csv=""
pred_out=""
metrics_out=""
n_est="10"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --train-csv) train_csv="$2"; shift 2 ;;
    --test-csv) test_csv="$2"; shift 2 ;;
    --pred-out) pred_out="$2"; shift 2 ;;
    --metrics-json-out) metrics_out="$2"; shift 2 ;;
    --n-estimators) n_est="$2"; shift 2 ;;
    *) shift 2 ;;
  esac
done

n_train=$(wc -l < "$train_csv")
n_test=$(wc -l < "$test_csv")

awk -F, '{ printf "%.12f\n", ($1 * 0.91 + 0.01) }' "$test_csv" > "$pred_out"

cat > "$metrics_out" <<EOF
{
  "xgboost_version": "3.5.0",
  "n_train": $n_train,
  "n_test": $n_test,
  "n_features": 16,
  "n_estimators": $n_est,
  "csv_parse_ms": 0.90,
  "dmatrix_init_ms": 0.50,
  "iter0_ms": 1.20,
  "iter1_to_n_ms": 3.80,
  "train_wall_ms": 5.00,
  "predict_wall_ms": 0.25,
  "peak_rss_kb": 18432
}
EOF
"#;

    let mock_lgb = write_executable_script(tmp.path(), "mock_m4_lgb", mock_lgb_script);
    let mock_xgb = write_executable_script(tmp.path(), "mock_m4_xgb", mock_xgb_script);

    let cfg = M4BenchConfig {
        suite: M4Suite::OracleParity,
        scale: M4Scale::Smoke,
        workloads: M4OracleWorkload::ALL.to_vec(),
        seed: 42,
        threads: Some(2),
        repeats: Some(1),
        n_estimators: Some(8),
        smoke: true,
        work_dir: Some(work_dir),
        require_oracles: true,
        ..M4BenchConfig::default()
    };

    let report = run_m4_bench_with_env(
        &cfg,
        Some(mock_lgb.as_os_str()),
        Some(mock_xgb.as_os_str()),
        Some(OsStr::new("")),
    )
    .expect("m4 oracle-parity mock run");

    assert_eq!(report.oracle_parity.len(), 3);

    // 1. dense-u4-lowcard: all 32 cols DenseU4 + 4 engines completed
    let u4_wl = &report.oracle_parity[0];
    assert_eq!(u4_wl.workload, "dense-u4-lowcard");
    assert_eq!(u4_wl.max_bin, 16);
    assert_eq!(u4_wl.runs.len(), 4);
    assert!(u4_wl.internal_bit_exact_verified);
    match &u4_wl.runs[0].outcome {
        M4OracleRunStatus::Completed(m) => {
            assert_eq!(m.dense_u4_columns, Some(32));
            assert_eq!(m.determinism_1t_vs_nt_verified, Some(true));
            assert!(matches!(m.eval, GroundTruthEval::Regression(ref r) if r.rmse < r.null_rmse));
        }
        M4OracleRunStatus::Skipped { reason } => panic!("unexpected skip: {reason}"),
    }

    // 2. wide-sparse-efb: 0-ULP Unbundled vs Lossless EFB + LightGBM bundle on/off + XGBoost
    let efb_wl = &report.oracle_parity[1];
    assert_eq!(efb_wl.workload, "wide-sparse-efb");
    assert_eq!(efb_wl.runs.len(), 7);
    assert!(efb_wl.internal_bit_exact_verified);
    let unb_vs_l0 = efb_wl
        .parity
        .iter()
        .find(|p| {
            p.lhs_engine == M4OracleEngine::ArborsumUnbundled
                && p.rhs_engine == M4OracleEngine::ArborsumEfbLossless
        })
        .expect("unbundled vs lossless parity");
    assert_eq!(unb_vs_l0.metrics.max_abs_diff, 0.0);

    // 3. low-feat-high-row: Auto uses RowMajorMultiValBin (> 0 B), ColWise uses 0 B, 0-ULP match!
    let lf_wl = &report.oracle_parity[2];
    assert_eq!(lf_wl.workload, "low-feat-high-row");
    assert_eq!(lf_wl.runs.len(), 5);
    assert!(lf_wl.internal_bit_exact_verified);
    match &lf_wl.runs[0].outcome {
        M4OracleRunStatus::Completed(m) => {
            assert!(m.row_major_storage_bytes.is_some_and(|b| b > 0));
        }
        M4OracleRunStatus::Skipped { reason } => panic!("unexpected skip: {reason}"),
    }
    match &lf_wl.runs[1].outcome {
        M4OracleRunStatus::Completed(m) => {
            assert_eq!(m.row_major_storage_bytes, Some(0));
        }
        M4OracleRunStatus::Skipped { reason } => panic!("unexpected skip: {reason}"),
    }
    let auto_vs_col = lf_wl
        .parity
        .iter()
        .find(|p| {
            p.lhs_engine == M4OracleEngine::ArborsumAuto
                && p.rhs_engine == M4OracleEngine::ArborsumColwise
        })
        .expect("auto vs colwise parity");
    assert_eq!(auto_vs_col.metrics.max_abs_diff, 0.0);

    // JSON & Markdown roundtrip
    write_json_file(&report, &json_path).expect("write m4 json");
    let md = render_m4_bench_markdown(&report);
    write_text_file(&md, &md_path).expect("write m4 md");

    let loaded: M4BenchReport =
        serde_json::from_str(&fs::read_to_string(&json_path).expect("read json"))
            .expect("deserialize m4 report");
    assert_eq!(loaded.arborsum_version, report.arborsum_version);
    assert_eq!(loaded.oracle_parity.len(), 3);
    assert!(md.contains("`dense-u4-lowcard`"));
    assert!(md.contains("`wide-sparse-efb`"));
    assert!(md.contains("`low-feat-high-row`"));
    assert!(md.contains("`lightgbm-col-nobundle`"));
    assert!(md.contains("## Cross-Engine Numerical Parity"));

    // Verify perf-worker execution and error handling
    let worker_cfg = M4BenchConfig {
        scale: M4Scale::Smoke,
        smoke: true,
        threads: Some(2),
        repeats: Some(1),
        n_estimators: Some(4),
        ..M4BenchConfig::default()
    };
    run_m4_perf_worker(&worker_cfg, "hist:hist_dense_u4_contiguous:dense_u4_scalar")
        .expect("hist perf-worker");
    run_m4_perf_worker(&worker_cfg, "part:partition_dense_u4_1m:dense_u4_scalar_1t")
        .expect("part perf-worker");
    run_m4_perf_worker(&worker_cfg, "oracle:dense-u4-lowcard:arborsum-auto")
        .expect("oracle perf-worker");

    assert!(run_m4_perf_worker(&worker_cfg, "invalid").is_err());
    assert!(run_m4_perf_worker(&worker_cfg, "hist:unknown:scalar").is_err());
    assert!(run_m4_perf_worker(&worker_cfg, "part:unknown:1t").is_err());
    assert!(run_m4_perf_worker(&worker_cfg, "oracle:dense-u4-lowcard:unknown").is_err());
}

fn assert_rel_close(a: f64, b: f64, label: &str) {
    assert!(
        (a - b).abs() <= 1e-12 * b.abs().max(1.0),
        "{label}: relative mismatch a={a:e}, b={b:e}"
    );
}

#[test]
fn m5_bench_cli_smoke_emits_valid_json_and_markdown() {
    let tmp = TempDirGuard::new("m5_cli_smoke");
    let json_path = tmp.path().join("reports/m5.json");
    let md_path = tmp.path().join("reports/m5.md");

    let t0 = std::time::Instant::now();
    let output = Command::new(env!("CARGO_BIN_EXE_arborsum-bench"))
        .env_remove(ENV_LIGHTGBM_BIN)
        .env_remove(ENV_XGBOOST_BIN)
        .env("PATH", "")
        .args([
            "bench-m5",
            "--suite",
            "all",
            "--threads",
            "2",
            "--repeats",
            "1",
            "--smoke",
            "--json-out",
        ])
        .arg(&json_path)
        .arg("--md-out")
        .arg(&md_path)
        .output()
        .expect("execute arborsum-bench bench-m5");
    let elapsed = t0.elapsed();

    assert!(
        output.status.success(),
        "bench-m5 CLI smoke failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    // Keep a generous debug-build ceiling (120s) so loaded 2-vCPU CI debug runners do not flake.
    assert!(
        elapsed.as_secs_f64() < 120.0,
        "bench-m5 --smoke took {:.2}s (expected < 120s)",
        elapsed.as_secs_f64()
    );

    let stdout = String::from_utf8(output.stdout).expect("valid utf8 stdout");
    assert!(stdout.contains("# ArborSum M5 Full Industrial GBDT & C++ Parity Report"));
    assert!(stdout.contains("## Suite 1: Categorical Parity (`WorkloadKind::CategoricalRich`)"));
    assert!(stdout.contains("## Suite 2: All 7 New M5 Objectives vs LightGBM & XGBoost"));
    assert!(
        stdout.contains("## Suite 3: GOSS, Monotone & Interaction Constraints, and Early Stopping")
    );

    let md_file = fs::read_to_string(&md_path).expect("read m5 markdown output");
    assert_eq!(md_file, stdout);

    let json_text = fs::read_to_string(&json_path).expect("read m5 json output");
    let report: M5BenchReport = serde_json::from_str(&json_text).expect("parse bench-m5 json");
    assert_eq!(report.suite, "all");
    assert_eq!(report.scale, "smoke");
    assert_eq!(report.requested_threads, Some(2));
    assert_eq!(report.effective_threads, 2);
    assert_eq!(report.requested_repeats, Some(1));
    assert_eq!(report.effective_repeats, 1);
    assert!(report.smoke);

    // Suite 1: CategoricalRich binary + regression
    assert_eq!(report.categorical_parity.len(), 2);
    for task in &report.categorical_parity {
        assert!(!task.categorical_cols.is_empty());
        assert!(task.max_cardinality >= 256);
        assert!(task.fisher_beats_numerical_baseline);
        assert!(task.determinism_1t_vs_nt_verified);
        assert!(task.raw_vs_quant_zero_ulp_verified);
        assert_eq!(task.raw_vs_quant_max_abs_diff, 0.0);
        assert!(task.raw_vs_quant_adversarial_rows >= 100);
        assert_eq!(task.runs.len(), 4);
        for run in &task.runs {
            match run.engine {
                M5Engine::ArborsumFisher => match &run.outcome {
                    M5RunStatus::Completed(m) => {
                        assert!(m.categorical_split_count.is_some_and(|c| c > 0));
                        assert_eq!(m.determinism_1t_vs_nt_verified, Some(true));
                        assert!(m.validation.primary_value.is_finite());
                    }
                    M5RunStatus::Skipped { reason } => panic!("unexpected skip: {reason}"),
                },
                M5Engine::ArborsumNumericalBaseline => {
                    assert!(matches!(run.outcome, M5RunStatus::Completed(_)));
                }
                M5Engine::Lightgbm | M5Engine::Xgboost => {
                    assert!(matches!(run.outcome, M5RunStatus::Skipped { .. }));
                }
                other => panic!("unexpected engine in Suite 1: {other:?}"),
            }
        }
    }

    // Suite 2: All 7 new M5 objectives (8 cases including Quantile 0.1 and 0.9)
    assert_eq!(report.objectives_suite.len(), 8);
    let expected_cases = [
        "l1",
        "huber",
        "quantile-p10",
        "quantile-p90",
        "poisson",
        "tweedie-p15",
        "multiclass-k4",
        "lambdarank-ndcg5",
    ];
    for (case, expected_id) in report.objectives_suite.iter().zip(expected_cases.iter()) {
        assert_eq!(case.case_id, *expected_id);
        assert!(case.determinism_1t_vs_nt_verified);
        assert!(case.zero_nan_verified);
        if *expected_id == "lambdarank-ndcg5" {
            assert!(
                case.degenerate_groups_embedded > 0,
                "expected embedded 1-row/all-zero/all-equal degenerate groups"
            );
        }
        assert_eq!(case.runs.len(), 3);
        match &case.runs[0].outcome {
            M5RunStatus::Completed(m) => {
                assert!(m.validation.primary_value.is_finite());
                assert!(m.train_total_ms.is_finite() && m.train_total_ms >= 0.0);
                if *expected_id == "multiclass-k4" {
                    let acc = m.validation.secondary_value.expect("multiclass accuracy");
                    assert!((0.0..=1.0).contains(&acc) && acc > 0.25);
                }
            }
            M5RunStatus::Skipped { reason } => panic!("unexpected skip: {reason}"),
        }
        assert!(matches!(case.runs[1].outcome, M5RunStatus::Skipped { .. }));
        assert!(matches!(case.runs[2].outcome, M5RunStatus::Skipped { .. }));
    }

    // Suite 3: GOSS, Monotone (L2 + L1), Interaction, Incremental Early Stopping
    let s3 = report
        .constraints_early_stop
        .as_ref()
        .expect("constraints_early_stop");
    assert!(s3.goss.determinism_1t_vs_nt_verified);
    assert!(s3.goss.goss_boost_speedup.is_finite() && s3.goss.goss_boost_speedup > 0.0);
    assert!(matches!(s3.goss.lightgbm_goss, M5RunStatus::Skipped { .. }));

    assert_eq!(s3.monotone.len(), 2);
    assert_eq!(s3.monotone[0].objective, "l2");
    assert_eq!(s3.monotone[1].objective, "l1");
    for m in &s3.monotone {
        assert_eq!(m.checked_pairs, M5_MONOTONE_CHECK_PAIRS);
        assert_eq!(m.violations, 0);
        assert!(m.determinism_1t_vs_nt_verified);
        assert!(m.constrained_metric.is_finite());
    }

    assert!(s3.interaction.total_paths_checked > 0);
    assert_eq!(s3.interaction.illegal_paths, 0);
    assert!(s3.interaction.determinism_1t_vs_nt_verified);

    assert_eq!(s3.early_stopping.len(), 3);
    for es in &s3.early_stopping {
        assert!(
            es.stopped_early,
            "{}: expected early stopping before max_estimators={}",
            es.case_id, es.max_estimators
        );
        assert_eq!(es.retained_trees, es.best_iteration.map_or(0, |i| i + 1));
        assert!(es.retained_trees < es.max_estimators as usize);
        assert!(es.incremental_vs_batch_zero_ulp);
        assert_eq!(es.incremental_vs_batch_max_abs_diff, 0.0);
        assert!(es.determinism_1t_vs_nt_verified);
        assert!(es.best_score.is_finite());
    }
}

#[test]
fn m5_bench_cli_and_config_reject_invalid_flags_without_clamping() {
    for (args, expected_substr) in [
        (
            vec![
                "bench-m5",
                "--suite",
                "categorical-parity",
                "--smoke",
                "--threads",
                "0",
            ],
            "num_threads",
        ),
        (
            vec![
                "bench-m5",
                "--suite",
                "categorical-parity",
                "--smoke",
                "--repeats",
                "0",
            ],
            "repeats",
        ),
        (
            vec![
                "bench-m5",
                "--suite",
                "categorical-parity",
                "--smoke",
                "--n-estimators",
                "0",
            ],
            "n_estimators",
        ),
        (
            vec!["bench-m5", "--suite", "unknown-suite", "--smoke"],
            "unknown-suite",
        ),
        (
            vec!["bench-m5", "--suite", "all", "--unknown-flag"],
            "--unknown-flag",
        ),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_arborsum-bench"))
            .args(&args)
            .output()
            .expect("execute arborsum-bench bench-m5 invalid args");
        assert!(
            !output.status.success(),
            "expected failure for args {args:?}, got exit 0"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(expected_substr),
            "expected '{expected_substr}' in stderr for {args:?}, got: {stderr}"
        );
    }

    let base = M5BenchConfig {
        suite: M5Suite::CategoricalParity,
        scale: M5Scale::Smoke,
        smoke: true,
        threads: Some(2),
        repeats: Some(1),
        ..M5BenchConfig::default()
    };

    for (bad_cfg, expected_field) in [
        (
            M5BenchConfig {
                threads: Some(0),
                ..base.clone()
            },
            "num_threads",
        ),
        (
            M5BenchConfig {
                threads: Some(MAX_POOL_THREADS + 1),
                ..base.clone()
            },
            "num_threads",
        ),
        (
            M5BenchConfig {
                repeats: Some(0),
                ..base.clone()
            },
            "repeats",
        ),
        (
            M5BenchConfig {
                n_estimators: Some(0),
                ..base.clone()
            },
            "n_estimators",
        ),
        (
            M5BenchConfig {
                learning_rate: 0.0,
                ..base.clone()
            },
            "learning_rate",
        ),
        (
            M5BenchConfig {
                learning_rate: f64::NAN,
                ..base.clone()
            },
            "learning_rate",
        ),
        (
            M5BenchConfig {
                num_leaves: 1,
                ..base.clone()
            },
            "num_leaves",
        ),
        (
            M5BenchConfig {
                train_fraction: 1.0,
                ..base.clone()
            },
            "train_fraction",
        ),
        (
            M5BenchConfig {
                pin_cpus: Some("8-2".to_string()),
                ..base.clone()
            },
            "pin_cpus",
        ),
        (
            M5BenchConfig {
                require_oracles: true,
                ..base
            },
            "require_oracles",
        ),
    ] {
        let err = run_m5_bench_with_env(&bad_cfg, None, None, Some(OsStr::new("")))
            .expect_err("invalid M5 config must fail");
        match err {
            ArborError::InvalidConfig { field, .. } => assert_eq!(field, expected_field),
            other => panic!("expected InvalidConfig({expected_field}), got {other:?}"),
        }
    }
}

#[cfg(unix)]
#[test]
fn m5_bench_mock_oracles_perf_workers_and_json_roundtrip() {
    let tmp = TempDirGuard::new("m5_mock_oracles");
    let work_dir = tmp.path().join("work");
    let json_path = tmp.path().join("m5_full.json");
    let md_path = tmp.path().join("m5_full.md");

    let mock_lgb_script = r#"#!/bin/sh
set -eu
task=""
data=""
out_model=""
in_model=""
out_result=""
obj="regression"
num_class="1"
goss="0"

for arg in "$@"; do
  case "$arg" in
    task=*) task="${arg#task=}" ;;
    data=*) data="${arg#data=}" ;;
    output_model=*) out_model="${arg#output_model=}" ;;
    input_model=*) in_model="${arg#input_model=}" ;;
    output_result=*) out_result="${arg#output_result=}" ;;
    objective=*) obj="${arg#objective=}" ;;
    num_class=*) num_class="${arg#num_class=}" ;;
    data_sample_strategy=goss) goss="1" ;;
  esac
done

if [ "$task" = "train" ]; then
  if [ "$obj" = "lambdarank" ]; then
    test -f "${data}.query"
  fi
  printf '%s %s %s\n' "$obj" "$num_class" "$goss" > "$out_model"
  exit 0
fi

if [ "$task" = "predict" ]; then
  read -r m_obj m_k m_goss < "$in_model"
  awk -F, -v obj="$m_obj" -v k="$m_k" '
    {
      y = $1 + 0.0
      if (obj == "binary") {
        p = (y > 0.5) ? 0.76 : 0.24
        printf "%.12f\n", p
      } else if (obj == "multiclass") {
        c = int(y)
        for (j = 0; j < k; j++) {
          if (j > 0) printf "\t"
          v = (j == c) ? 0.70 : (0.30 / (k - 1))
          printf "%.12f", v
        }
        printf "\n"
      } else if (obj == "poisson" || obj == "tweedie") {
        v = (y > 0.05) ? (y * 0.9 + 0.1) : 0.25
        printf "%.12f\n", v
      } else {
        printf "%.12f\n", (y * 0.9 + 0.05)
      }
    }
  ' "$data" > "$out_result"
  exit 0
fi

exit 2
"#;

    let mock_xgb_script = r#"#!/bin/sh
set -eu
train_csv=""
test_csv=""
pred_out=""
metrics_out=""
objective="reg:squarederror"
n_est="10"
num_class="1"
train_group=""
has_qa="0"
has_hs="0"
has_tp="0"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --train-csv) train_csv="$2"; shift 2 ;;
    --test-csv) test_csv="$2"; shift 2 ;;
    --pred-out) pred_out="$2"; shift 2 ;;
    --metrics-json-out) metrics_out="$2"; shift 2 ;;
    --objective) objective="$2"; shift 2 ;;
    --n-estimators) n_est="$2"; shift 2 ;;
    --num-class) num_class="$2"; shift 2 ;;
    --train-group) train_group="$2"; shift 2 ;;
    --quantile-alpha) has_qa="1"; shift 2 ;;
    --huber-slope) has_hs="1"; shift 2 ;;
    --tweedie-variance-power) has_tp="1"; shift 2 ;;
    *) shift 2 ;;
  esac
done

if [ "$objective" = "reg:quantileerror" ] && [ "$has_qa" != "1" ]; then exit 3; fi
if [ "$objective" = "reg:pseudohubererror" ] && [ "$has_hs" != "1" ]; then exit 4; fi
if [ "$objective" = "reg:tweedie" ] && [ "$has_tp" != "1" ]; then exit 5; fi
if [ "$objective" = "rank:ndcg" ]; then test -n "$train_group" && test -f "$train_group"; fi

n_train=$(wc -l < "$train_csv")
n_test=$(wc -l < "$test_csv")

awk -F, -v obj="$objective" -v k="$num_class" '
  {
    y = $1 + 0.0
    if (obj == "binary:logistic") {
      p = (y > 0.5) ? 0.74 : 0.26
      printf "%.12f\n", p
    } else if (obj == "multi:softprob") {
      c = int(y)
      for (j = 0; j < k; j++) {
        if (j > 0) printf "\t"
        v = (j == c) ? 0.67 : (0.33 / (k - 1))
        printf "%.12f", v
      }
      printf "\n"
    } else if (obj == "count:poisson" || obj == "reg:tweedie") {
      v = (y > 0.05) ? (y * 0.88 + 0.12) : 0.30
      printf "%.12f\n", v
    } else {
      printf "%.12f\n", (y * 0.88 + 0.04)
    }
  }
' "$test_csv" > "$pred_out"

cat > "$metrics_out" <<EOF
{
  "xgboost_version": "3.5.0",
  "n_train": $n_train,
  "n_test": $n_test,
  "n_features": 16,
  "n_estimators": $n_est,
  "csv_parse_ms": 0.75,
  "dmatrix_init_ms": 0.55,
  "iter0_ms": 1.15,
  "iter1_to_n_ms": 3.60,
  "train_wall_ms": 4.75,
  "predict_wall_ms": 0.22,
  "peak_rss_kb": 16384
}
EOF
"#;

    let mock_lgb = write_executable_script(tmp.path(), "mock_m5_lgb", mock_lgb_script);
    let mock_xgb = write_executable_script(tmp.path(), "mock_m5_xgb", mock_xgb_script);

    let cfg = M5BenchConfig {
        suite: M5Suite::All,
        scale: M5Scale::Smoke,
        seed: 42,
        threads: Some(2),
        repeats: Some(1),
        n_estimators: Some(8),
        smoke: true,
        work_dir: Some(work_dir),
        require_oracles: true,
        ..M5BenchConfig::default()
    };

    let report = run_m5_bench_with_env(
        &cfg,
        Some(mock_lgb.as_os_str()),
        Some(mock_xgb.as_os_str()),
        Some(OsStr::new("")),
    )
    .expect("m5 all-suites mock-oracle run");

    // Verify all LightGBM and XGBoost runs completed across Suite 1, Suite 2, and Suite 3.
    assert_eq!(report.categorical_parity.len(), 2);
    for task in &report.categorical_parity {
        assert_eq!(task.runs.len(), 4);
        assert!(
            task.runs
                .iter()
                .all(|r| matches!(r.outcome, M5RunStatus::Completed(_)))
        );
        assert_eq!(task.parity.len(), 4);
    }

    assert_eq!(report.objectives_suite.len(), 8);
    for case in &report.objectives_suite {
        assert_eq!(case.runs.len(), 3);
        assert!(
            case.runs
                .iter()
                .all(|r| matches!(r.outcome, M5RunStatus::Completed(_)))
        );
        assert_eq!(case.parity.len(), 3);
    }

    let s3 = report
        .constraints_early_stop
        .as_ref()
        .expect("constraints_early_stop");
    assert!(matches!(s3.goss.lightgbm_goss, M5RunStatus::Completed(_)));
    assert!(s3.goss.goss_vs_lightgbm_parity.is_some());

    // JSON & GFM Markdown roundtrip with relative tolerance on floating-point timing fields.
    write_json_file(&report, &json_path).expect("write m5 json");
    let md = render_m5_bench_markdown(&report);
    write_text_file(&md, &md_path).expect("write m5 md");

    let loaded: M5BenchReport =
        serde_json::from_str(&fs::read_to_string(&json_path).expect("read m5 json"))
            .expect("deserialize m5 report");
    assert_eq!(loaded.arborsum_version, report.arborsum_version);
    assert_eq!(loaded.suite, report.suite);
    assert_eq!(loaded.scale, report.scale);
    assert_eq!(
        loaded.categorical_parity.len(),
        report.categorical_parity.len()
    );
    assert_eq!(loaded.objectives_suite.len(), report.objectives_suite.len());

    for (lt, rt) in loaded
        .categorical_parity
        .iter()
        .zip(report.categorical_parity.iter())
    {
        assert_eq!(lt.task_id, rt.task_id);
        for (lr, rr) in lt.runs.iter().zip(rt.runs.iter()) {
            if let (M5RunStatus::Completed(lm), M5RunStatus::Completed(rm)) =
                (&lr.outcome, &rr.outcome)
            {
                assert_rel_close(lm.train_total_ms, rm.train_total_ms, "cat train_total_ms");
                assert_rel_close(lm.predict_ms, rm.predict_ms, "cat predict_ms");
                assert_rel_close(
                    lm.validation.primary_value,
                    rm.validation.primary_value,
                    "cat primary_value",
                );
            }
        }
    }
    for (lc, rc) in loaded
        .objectives_suite
        .iter()
        .zip(report.objectives_suite.iter())
    {
        assert_eq!(lc.case_id, rc.case_id);
        for (lr, rr) in lc.runs.iter().zip(rc.runs.iter()) {
            if let (M5RunStatus::Completed(lm), M5RunStatus::Completed(rm)) =
                (&lr.outcome, &rr.outcome)
            {
                assert_rel_close(lm.train_total_ms, rm.train_total_ms, "obj train_total_ms");
                assert_rel_close(lm.predict_ms, rm.predict_ms, "obj predict_ms");
            }
        }
    }
    let ls3 = loaded
        .constraints_early_stop
        .as_ref()
        .expect("loaded constraints_early_stop");
    assert_rel_close(
        ls3.goss.arborsum_goss_boost_ms,
        s3.goss.arborsum_goss_boost_ms,
        "goss boost_ms",
    );
    for (les, res) in ls3.early_stopping.iter().zip(s3.early_stopping.iter()) {
        assert_eq!(les.best_iteration, res.best_iteration);
        assert_eq!(les.retained_trees, res.retained_trees);
        assert_rel_close(
            les.incremental_fit_ms,
            res.incremental_fit_ms,
            "es incremental_fit_ms",
        );
    }

    let md_back = fs::read_to_string(&md_path).expect("read m5 md");
    assert!(md_back.contains("### Categorical Cross-Engine Prediction Parity"));
    assert!(md_back.contains("### Objectives Cross-Engine Prediction Parity"));
    assert!(md_back.contains("`multiclass-k4`"));
    assert!(md_back.contains("`lambdarank-ndcg5`"));
    assert!(md_back.contains("`lightgbm-goss`"));
    assert!(md_back.contains("0/10000"));
    assert!(md_back.contains("`binary-auc`"));

    // Verify perf-worker execution and strict rejection of unknown specs.
    let worker_cfg = M5BenchConfig {
        scale: M5Scale::Smoke,
        smoke: true,
        threads: Some(2),
        repeats: Some(1),
        n_estimators: Some(4),
        ..M5BenchConfig::default()
    };
    run_m5_perf_worker(&worker_cfg, "cat:categorical-rich-binary:arborsum-fisher")
        .expect("cat perf-worker");
    run_m5_perf_worker(&worker_cfg, "obj:lambdarank-ndcg5").expect("obj perf-worker");
    run_m5_perf_worker(&worker_cfg, "constraint:goss").expect("goss perf-worker");
    run_m5_perf_worker(&worker_cfg, "constraint:monotone-l1").expect("monotone-l1 perf-worker");
    run_m5_perf_worker(&worker_cfg, "constraint:interaction").expect("interaction perf-worker");
    run_m5_perf_worker(&worker_cfg, "constraint:early-stop-l2").expect("early-stop perf-worker");

    assert!(run_m5_perf_worker(&worker_cfg, "bad_spec").is_err());
    assert!(run_m5_perf_worker(&worker_cfg, "cat:unknown:arborsum-fisher").is_err());
    assert!(run_m5_perf_worker(&worker_cfg, "cat:categorical-rich-binary:unknown").is_err());
    assert!(run_m5_perf_worker(&worker_cfg, "obj:unknown").is_err());
    assert!(run_m5_perf_worker(&worker_cfg, "constraint:unknown").is_err());
}

#[test]
fn m6_bench_cli_smoke_emits_valid_json_and_markdown() {
    let tmp = TempDirGuard::new("m6_cli_smoke");
    let json_path = tmp.path().join("reports/m6.json");
    let md_path = tmp.path().join("reports/m6.md");

    let output = Command::new(env!("CARGO_BIN_EXE_arborsum-bench"))
        .env_remove(ENV_LIGHTGBM_BIN)
        .env_remove(ENV_XGBOOST_BIN)
        .env("PATH", "")
        .args([
            "bench-m6",
            "--suite",
            "all",
            "--threads",
            "2",
            "--repeats",
            "1",
            "--smoke",
            "--json-out",
        ])
        .arg(&json_path)
        .arg("--md-out")
        .arg(&md_path)
        .output()
        .expect("execute arborsum-bench bench-m6");

    assert!(
        output.status.success(),
        "bench-m6 CLI smoke failed: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8(output.stdout).expect("valid utf8 stdout");
    assert!(
        stdout.contains("# ArborSum M6 Serialization, Interop & CPU Performance Sprint Report")
    );
    assert!(
        stdout.contains(
            "## Suite 1: Native Codecs & Live Bidirectional C++ Interop (`interop-parity`)"
        )
    );
    assert!(
        stdout.contains(
            "## Suite 2: Safe Branchless & Array-Layout CPU Inference (`inference-sprint`)"
        )
    );
    assert!(stdout.contains("## Suite 3: Hardware-Counter Training Sprint (`training-sprint`)"));

    let md_file = fs::read_to_string(&md_path).expect("read m6 markdown output");
    assert_eq!(md_file, stdout);

    let json_text = fs::read_to_string(&json_path).expect("read m6 json output");
    let report: M6BenchReport = serde_json::from_str(&json_text).expect("parse bench-m6 json");
    assert_eq!(report.suite, "all");
    assert_eq!(report.scale, "smoke");
    assert_eq!(report.requested_threads, Some(2));
    assert_eq!(report.effective_threads, 2);
    assert_eq!(report.requested_repeats, Some(1));
    assert_eq!(report.effective_repeats, 1);
    assert!(report.smoke);

    // Suite 1: all 5 tasks with native 0-ULP .arbor & JSON + self LGB/XGB round-trips
    assert_eq!(report.interop_parity.len(), 5);
    let expected_tasks = [
        "l2",
        "binary",
        "poisson",
        "multiclass-k4",
        "categorical-rich",
    ];
    for (task, expected_id) in report.interop_parity.iter().zip(expected_tasks.iter()) {
        assert_eq!(task.task_id, *expected_id);
        assert_eq!(task.native_codecs.len(), 4);
        for c in &task.native_codecs {
            assert!(c.encoded_bytes > 0);
            assert!(c.save_ms.is_finite() && c.save_ms >= 0.0);
            assert!(c.load_ms.is_finite() && c.load_ms >= 0.0);
            match c.codec.as_str() {
                "arbor-v1" | "native-json" => {
                    assert!(c.zero_ulp_verified);
                    assert_eq!(c.max_abs_diff, 0.0);
                }
                "lightgbm-txt-self" => {
                    assert!(c.max_abs_diff <= M6_LGB_PARITY_TOL);
                }
                "xgboost-json-self" => {
                    assert!(c.max_abs_diff <= M6_XGB_F32_PARITY_TOL);
                    let rt = c
                        .f64_roundtrip_max_abs_diff
                        .expect("xgboost self f64 round-trip diff");
                    assert!(rt <= M6_XGB_F64_ROUNDTRIP_TOL);
                }
                other => panic!("unexpected codec '{other}'"),
            }
        }
        assert_eq!(task.live_interop.len(), 4);
        assert!(
            task.live_interop
                .iter()
                .all(|e| matches!(e.outcome, M6LiveInteropStatus::Skipped { .. }))
        );
    }

    // Suite 2: 10 scenarios covering FlatArrayTree<6>, deep ILP (d=8), stump (d=0), ColMajor, Csr, mixed cat
    assert_eq!(report.inference_sprint.len(), 10);
    for entry in &report.inference_sprint {
        assert!(
            entry.zero_ulp_verified,
            "0-ULP failed for {}",
            entry.scenario
        );
        assert!(entry.batch_1t_ns_per_row.is_finite() && entry.batch_1t_ns_per_row > 0.0);
        assert!(entry.batch_nt_ns_per_row.is_finite() && entry.batch_nt_ns_per_row > 0.0);
        assert!(entry.batch_1t_mrows_per_sec.is_finite() && entry.batch_1t_mrows_per_sec > 0.0);
        assert!(entry.batch_nt_mrows_per_sec.is_finite() && entry.batch_nt_mrows_per_sec > 0.0);
        if entry.scenario == "deep_ilp8_d8_row_f32" {
            assert_eq!(entry.max_tree_depth, 8);
        } else if entry.scenario == "stump_d0_row_f32" {
            assert_eq!(entry.max_tree_depth, 0);
        } else if entry.scenario.starts_with("flat_array_d6_") {
            assert_eq!(entry.max_tree_depth, 6);
        } else if entry.scenario.starts_with("mixed_cat_") {
            assert!(entry.has_categorical_splits);
        }
    }

    // Suite 3: 3 hotspot micro-kernels + 4 training-sprint workloads
    let s3 = report
        .training_sprint
        .as_ref()
        .expect("training_sprint report");
    assert!(s3.micro_kernels.len() >= 3);
    assert!(s3.micro_kernels.iter().all(|k| k.zero_ulp_verified));
    assert!(
        s3.micro_kernels
            .iter()
            .any(|k| k.benchmark == "hist_subtract_100f_x_256b")
    );

    assert_eq!(s3.workloads.len(), 4);
    let expected_wls = [
        "wide-sparse-efb",
        "dense-u4-lowcard",
        "dense-regression",
        "multiclass-k4",
    ];
    for (wl, expected_slug) in s3.workloads.iter().zip(expected_wls.iter()) {
        assert_eq!(wl.workload, *expected_slug);
        assert!(wl.internal_invariants_verified);
        if *expected_slug == "wide-sparse-efb" {
            let unb_vs_l0 = wl
                .parity
                .iter()
                .find(|p| {
                    p.lhs_engine == M6TrainEngine::ArborsumUnbundled
                        && p.rhs_engine == M6TrainEngine::ArborsumEfbLossless
                })
                .expect("unbundled vs lossless parity");
            assert_eq!(unb_vs_l0.metrics.max_abs_diff, 0.0);
        }
        for run in &wl.runs {
            match run.engine {
                M6TrainEngine::LightgbmCol | M6TrainEngine::XgboostLossguide => {
                    assert!(matches!(run.outcome, M6TrainRunStatus::Skipped { .. }));
                }
                _ => match &run.outcome {
                    M6TrainRunStatus::Completed(m) => {
                        assert_eq!(m.determinism_1t_vs_nt_verified, Some(true));
                        assert!(m.train_total_ms.is_finite() && m.train_total_ms >= 0.0);
                        if *expected_slug == "dense-u4-lowcard" {
                            assert_eq!(m.dense_u4_columns, Some(wl.n_cols));
                        }
                    }
                    M6TrainRunStatus::Skipped { reason } => {
                        panic!("unexpected ArborSum skip: {reason}");
                    }
                },
            }
        }
    }
}

#[test]
fn m6_bench_cli_and_config_reject_invalid_flags_without_clamping() {
    for (args, expected_substr) in [
        (
            vec![
                "bench-m6",
                "--suite",
                "interop-parity",
                "--smoke",
                "--threads",
                "0",
            ],
            "num_threads",
        ),
        (
            vec![
                "bench-m6",
                "--suite",
                "interop-parity",
                "--smoke",
                "--repeats",
                "0",
            ],
            "repeats",
        ),
        (
            vec![
                "bench-m6",
                "--suite",
                "interop-parity",
                "--smoke",
                "--pin-cpus",
                "8-2",
            ],
            "pin_cpus",
        ),
        (
            vec!["bench-m6", "--suite", "unknown-suite", "--smoke"],
            "unknown-suite",
        ),
        (
            vec!["bench-m6", "--suite", "all", "--unknown-flag"],
            "--unknown-flag",
        ),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_arborsum-bench"))
            .args(&args)
            .output()
            .expect("execute arborsum-bench bench-m6 invalid args");
        assert!(
            !output.status.success(),
            "expected failure for args {args:?}, got exit 0"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(expected_substr),
            "expected '{expected_substr}' in stderr for {args:?}, got: {stderr}"
        );
    }

    let base = M6BenchConfig {
        suite: M6Suite::InteropParity,
        scale: M6Scale::Smoke,
        smoke: true,
        threads: Some(2),
        repeats: Some(1),
        ..M6BenchConfig::default()
    };

    for (bad_cfg, expected_field) in [
        (
            M6BenchConfig {
                threads: Some(0),
                ..base.clone()
            },
            "num_threads",
        ),
        (
            M6BenchConfig {
                threads: Some(MAX_POOL_THREADS + 1),
                ..base.clone()
            },
            "num_threads",
        ),
        (
            M6BenchConfig {
                repeats: Some(0),
                ..base.clone()
            },
            "repeats",
        ),
        (
            M6BenchConfig {
                train_fraction: 0.0,
                ..base.clone()
            },
            "train_fraction",
        ),
        (
            M6BenchConfig {
                train_fraction: 1.0,
                ..base.clone()
            },
            "train_fraction",
        ),
        (
            M6BenchConfig {
                pin_cpus: Some("9-1".to_string()),
                ..base.clone()
            },
            "pin_cpus",
        ),
        (
            M6BenchConfig {
                require_oracles: true,
                ..base
            },
            "require_oracles",
        ),
    ] {
        let err = run_m6_bench_with_env(&bad_cfg, None, None, Some(OsStr::new("")))
            .expect_err("invalid M6 config must fail");
        match err {
            ArborError::InvalidConfig { field, .. } => assert_eq!(field, expected_field),
            other => panic!("expected InvalidConfig({expected_field}), got {other:?}"),
        }
    }
}

#[cfg(unix)]
#[test]
fn m6_t23_t24_bench_mock_bidirectional_interop_and_perf_workers() {
    let tmp = TempDirGuard::new("m6_mock_interop");
    let work_dir = tmp.path().join("work");
    let json_path = tmp.path().join("m6_full.json");
    let md_path = tmp.path().join("m6_full.md");

    // Mock LightGBM executable supporting BOTH directions of M6-T23:
    // - `task=train`: emits a valid multi-split LightGBM v4 `.txt` model (including
    //   MissingType::None, MissingType::NaN, categorical uint32_t bitsets, and K=4 multiclass).
    // - `task=predict`: runs a POSIX awk LightGBM `.txt` evaluator over any model (either its own
    //   trained model or ArborSum's `to_lightgbm_text()` export) with exact `double` precision.
    let mock_lgb_script = r#"#!/bin/sh
set -eu
task=""
data=""
out_model=""
in_model=""
out_result=""
obj="regression"
num_class="1"
cat_feat=""

for arg in "$@"; do
  case "$arg" in
    task=*) task="${arg#task=}" ;;
    data=*) data="${arg#data=}" ;;
    output_model=*) out_model="${arg#output_model=}" ;;
    input_model=*) in_model="${arg#input_model=}" ;;
    output_result=*) out_result="${arg#output_result=}" ;;
    objective=*) obj="${arg#objective=}" ;;
    num_class=*) num_class="${arg#num_class=}" ;;
    categorical_feature=*) cat_feat="${arg#categorical_feature=}" ;;
  esac
done

if [ "$task" = "train" ]; then
  n_cols=$(awk -F, 'NR==1 { print NF - 1; exit }' "$data")
  max_idx=$((n_cols - 1))
  fnames=""
  finfos=""
  i=0
  while [ "$i" -lt "$n_cols" ]; do
    if [ "$i" -gt 0 ]; then
      fnames="$fnames Column_$i"
      finfos="$finfos none"
    else
      fnames="Column_0"
      finfos="none"
    fi
    i=$((i + 1))
  done

  if [ "$obj" = "multiclass" ]; then
    cat > "$out_model" <<EOF
tree
version=v4
num_class=$num_class
num_tree_per_iteration=$num_class
label_index=0
max_feature_idx=$max_idx
objective=multiclass num_class:$num_class
feature_names=$fnames
feature_infos=$finfos

Tree=0
num_leaves=2
num_cat=0
split_feature=0
split_gain=1.0
threshold=0.25
decision_type=10
left_child=-1
right_child=-2
leaf_value=0.35 -0.25
shrinkage=1

Tree=1
num_leaves=2
num_cat=0
split_feature=1
split_gain=1.0
threshold=-0.1
decision_type=0
left_child=-1
right_child=-2
leaf_value=-0.2 0.3
shrinkage=1

Tree=2
num_leaves=2
num_cat=0
split_feature=2
split_gain=1.0
threshold=0.0
decision_type=8
left_child=-1
right_child=-2
leaf_value=0.15 -0.1
shrinkage=1

Tree=3
num_leaves=1
num_cat=0
split_feature=
split_gain=
threshold=
decision_type=
left_child=
right_child=
leaf_value=-0.05
shrinkage=1

end of trees
EOF
  elif [ -n "$cat_feat" ]; then
    c0=$(printf '%s' "$cat_feat" | cut -d, -f1)
    cat > "$out_model" <<EOF
tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=$max_idx
objective=binary sigmoid:1
feature_names=$fnames
feature_infos=$finfos

Tree=0
num_leaves=3
num_cat=1
split_feature=$c0 0
split_gain=2.0 1.0
threshold=0 0.15
decision_type=1 10
left_child=1 -3
right_child=-1 -2
leaf_value=-0.4 0.55 -0.15
cat_boundaries=0 1
cat_threshold=21
shrinkage=1

end of trees
EOF
  else
    obj_hdr="$obj"
    if [ "$obj" = "binary" ]; then obj_hdr="binary sigmoid:1"; fi
    cat > "$out_model" <<EOF
tree
version=v4
num_class=1
num_tree_per_iteration=1
label_index=0
max_feature_idx=$max_idx
objective=$obj_hdr
feature_names=$fnames
feature_infos=$finfos

Tree=0
num_leaves=3
num_cat=0
split_feature=0 1
split_gain=2.0 1.0
threshold=0.1 -0.2
decision_type=10 0
left_child=1 -3
right_child=-1 -2
leaf_value=0.45 -0.35 0.15
shrinkage=1

end of trees
EOF
  fi
  exit 0
fi

if [ "$task" = "predict" ]; then
  awk -v model_file="$in_model" '
    BEGIN {
      p2[0] = 1
      for (i = 1; i <= 32; i++) p2[i] = p2[i - 1] * 2
      n_trees = 0
      ntpi = 1
      obj = "regression"
      in_trees = 1
      cur = -1
      while ((getline line < model_file) > 0) {
        sub(/\r$/, "", line)
        if (line == "end of trees") { in_trees = 0; continue }
        if (!in_trees) continue
        if (line ~ /^num_tree_per_iteration=/) { ntpi = substr(line, 24) + 0; continue }
        if (line ~ /^objective=/) { obj = substr(line, 11); continue }
        if (line ~ /^Tree=/) {
          cur = substr(line, 6) + 0
          if (cur + 1 > n_trees) n_trees = cur + 1
          continue
        }
        if (cur < 0) continue
        eq = index(line, "=")
        if (eq == 0) continue
        k = substr(line, 1, eq - 1)
        v = substr(line, eq + 1)
        if (k == "num_leaves") { t_nl[cur] = v + 0 }
        else if (k == "split_feature") { n = split(v, a, " "); for (i = 1; i <= n; i++) t_sf[cur, i - 1] = a[i] + 0 }
        else if (k == "threshold") { n = split(v, a, " "); for (i = 1; i <= n; i++) t_th[cur, i - 1] = a[i] + 0.0 }
        else if (k == "decision_type") { n = split(v, a, " "); for (i = 1; i <= n; i++) t_dt[cur, i - 1] = a[i] + 0 }
        else if (k == "left_child") { n = split(v, a, " "); for (i = 1; i <= n; i++) t_lc[cur, i - 1] = a[i] + 0 }
        else if (k == "right_child") { n = split(v, a, " "); for (i = 1; i <= n; i++) t_rc[cur, i - 1] = a[i] + 0 }
        else if (k == "leaf_value") { n = split(v, a, " "); for (i = 1; i <= n; i++) t_lv[cur, i - 1] = a[i] + 0.0 }
        else if (k == "cat_boundaries") { n = split(v, a, " "); for (i = 1; i <= n; i++) t_cb[cur, i - 1] = a[i] + 0 }
        else if (k == "cat_threshold") { n = split(v, a, " "); for (i = 1; i <= n; i++) t_ct[cur, i - 1] = a[i] + 0 }
      }
      close(model_file)
      split(obj, otoks, " ")
      obj_primary = otoks[1]
      FS = ","
    }
    {
      for (k = 0; k < ntpi; k++) acc[k] = 0.0
      for (t = 0; t < n_trees; t++) {
        if (t_nl[t] <= 1) {
          lv = t_lv[t, 0]
        } else {
          u = 0
          while (u >= 0) {
            f = t_sf[t, u]
            tok = $(f + 2)
            gsub(/^[ \t]+|[ \t]+$/, "", tok)
            is_nan = (tok == "" || tolower(tok) == "nan")
            dt = t_dt[t, u]
            is_cat = dt % 2
            dft_left = int(dt / 2) % 2
            mtype = int(dt / 4) % 4
            if (is_cat == 1) {
              go_left = 0
              if (!is_nan) {
                iv = tok + 0.0
                if (iv >= 0) {
                  code = int(iv)
                  cidx = int(t_th[t, u])
                  b0 = t_cb[t, cidx]
                  b1 = t_cb[t, cidx + 1]
                  w_idx = int(code / 32)
                  bit = code % 32
                  if (b0 + w_idx < b1) {
                    word = t_ct[t, b0 + w_idx]
                    if (int(word / p2[bit]) % 2 == 1) go_left = 1
                  }
                }
              }
            } else {
              thr = t_th[t, u]
              if (is_nan) {
                go_left = (mtype == 0) ? ((0.0 <= thr) ? 1 : 0) : dft_left
              } else {
                val = tok + 0.0
                if (mtype == 1 && (val >= -1e-35 && val <= 1e-35)) {
                  go_left = dft_left
                } else {
                  go_left = (val <= thr) ? 1 : 0
                }
              }
            }
            u = go_left ? t_lc[t, u] : t_rc[t, u]
          }
          lv = t_lv[t, -1 - u]
        }
        acc[t % ntpi] += lv
      }
      if (obj_primary == "binary") {
        printf "%.17g\n", 1.0 / (1.0 + exp(-acc[0]))
      } else if (obj_primary == "poisson") {
        printf "%.17g\n", exp(acc[0])
      } else if (obj_primary == "multiclass") {
        mx = acc[0]
        for (k = 1; k < ntpi; k++) if (acc[k] > mx) mx = acc[k]
        z = 0.0
        for (k = 0; k < ntpi; k++) { ex[k] = exp(acc[k] - mx); z += ex[k] }
        for (k = 0; k < ntpi; k++) {
          if (k > 0) printf "\t"
          printf "%.17g", ex[k] / z
        }
        printf "\n"
      } else {
        printf "%.17g\n", acc[0]
      }
    }
  ' "$data" > "$out_result"
  exit 0
fi

exit 2
"#;

    // Mock `xgb_oracle` supporting BOTH train+predict (`--model-out`) AND predict-only
    // (`--model-in`) modes of M6-T24 via a POSIX awk XGBoost v3.5.0 JSON evaluator.
    let mock_xgb_script = r#"#!/bin/sh
set -eu
train_csv=""
test_csv=""
pred_out=""
metrics_out=""
model_in=""
model_out=""
objective="reg:squarederror"
n_est="8"
num_class="1"
cat_cols=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --train-csv) train_csv="$2"; shift 2 ;;
    --test-csv) test_csv="$2"; shift 2 ;;
    --pred-out) pred_out="$2"; shift 2 ;;
    --metrics-json-out) metrics_out="$2"; shift 2 ;;
    --model-in) model_in="$2"; shift 2 ;;
    --model-out) model_out="$2"; shift 2 ;;
    --objective) objective="$2"; shift 2 ;;
    --n-estimators) n_est="$2"; shift 2 ;;
    --num-class) num_class="$2"; shift 2 ;;
    --cat-cols) cat_cols="$2"; shift 2 ;;
    *) shift 2 ;;
  esac
done

n_test=$(wc -l < "$test_csv")
n_cols=$(awk -F, 'NR==1 { print NF - 1; exit }' "$test_csv")

if [ -n "$model_in" ]; then
  if [ -n "$train_csv" ]; then exit 9; fi
  eval_model="$model_in"
  n_train=0
else
  n_train=$(wc -l < "$train_csv")
  eval_model="${model_out:-${pred_out}.tmp_model.json}"
  if [ "$objective" = "multi:softprob" ]; then
    cat > "$eval_model" <<EOF
{"learner":{"attributes":{},"feature_names":[],"feature_types":[],"gradient_booster":{"model":{"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"4"},"iteration_indptr":[0,4],"tree_info":[0,1,2,3],"trees":[{"base_weights":[0.0,0.3,-0.2],"categories":[],"categories_nodes":[],"categories_segments":[],"categories_sizes":[],"default_left":[1,0,0],"id":0,"left_children":[1,-1,-1],"loss_changes":[1.0,0.0,0.0],"parents":[2147483647,0,0],"right_children":[2,-1,-1],"split_conditions":[0.2,0.3,-0.2],"split_indices":[0,0,0],"split_type":[0,0,0],"sum_hessian":[10.0,5.0,5.0],"tree_param":{"num_deleted":"0","num_feature":"$n_cols","num_nodes":"3","size_leaf_vector":"1"}},{"base_weights":[0.0,-0.25,0.25],"categories":[],"categories_nodes":[],"categories_segments":[],"categories_sizes":[],"default_left":[0,0,0],"id":1,"left_children":[1,-1,-1],"loss_changes":[1.0,0.0,0.0],"parents":[2147483647,0,0],"right_children":[2,-1,-1],"split_conditions":[-0.1,-0.25,0.25],"split_indices":[1,0,0],"split_type":[0,0,0],"sum_hessian":[10.0,5.0,5.0],"tree_param":{"num_deleted":"0","num_feature":"$n_cols","num_nodes":"3","size_leaf_vector":"1"}},{"base_weights":[0.0,0.1,-0.15],"categories":[],"categories_nodes":[],"categories_segments":[],"categories_sizes":[],"default_left":[1,0,0],"id":2,"left_children":[1,-1,-1],"loss_changes":[1.0,0.0,0.0],"parents":[2147483647,0,0],"right_children":[2,-1,-1],"split_conditions":[0.0,0.1,-0.15],"split_indices":[2,0,0],"split_type":[0,0,0],"sum_hessian":[10.0,5.0,5.0],"tree_param":{"num_deleted":"0","num_feature":"$n_cols","num_nodes":"3","size_leaf_vector":"1"}},{"base_weights":[0.05],"categories":[],"categories_nodes":[],"categories_segments":[],"categories_sizes":[],"default_left":[0],"id":3,"left_children":[-1],"loss_changes":[0.0],"parents":[2147483647],"right_children":[-1],"split_conditions":[0.05],"split_indices":[0],"split_type":[0],"sum_hessian":[10.0],"tree_param":{"num_deleted":"0","num_feature":"$n_cols","num_nodes":"1","size_leaf_vector":"1"}}]},"name":"gbtree"},"learner_model_param":{"base_score":"[0.1,-0.1,0.0,0.0]","boost_from_average":"1","num_class":"4","num_feature":"$n_cols","num_target":"1"},"objective":{"name":"multi:softprob","softmax_multiclass_param":{"num_class":"4"}}},"version":[3,5,0]}
EOF
  elif [ -n "$cat_cols" ]; then
    c0=$(printf '%s' "$cat_cols" | cut -d, -f1)
    cat > "$eval_model" <<EOF
{"learner":{"attributes":{},"feature_names":[],"feature_types":[],"gradient_booster":{"model":{"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"1"},"iteration_indptr":[0,1],"tree_info":[0],"trees":[{"base_weights":[0.0,0.35,-0.25],"categories":[0,2,4],"categories_nodes":[0],"categories_segments":[0],"categories_sizes":[3],"default_left":[1,0,0],"id":0,"left_children":[1,-1,-1],"loss_changes":[1.0,0.0,0.0],"parents":[2147483647,0,0],"right_children":[2,-1,-1],"split_conditions":[0.0,0.35,-0.25],"split_indices":[$c0,0,0],"split_type":[1,0,0],"sum_hessian":[10.0,5.0,5.0],"tree_param":{"num_deleted":"0","num_feature":"$n_cols","num_nodes":"3","size_leaf_vector":"1"}}]},"name":"gbtree"},"learner_model_param":{"base_score":"[0.5]","boost_from_average":"1","num_class":"0","num_feature":"$n_cols","num_target":"1"},"objective":{"name":"binary:logistic","reg_loss_param":{"scale_pos_weight":"1"}}},"version":[3,5,0]}
EOF
  else
    bscore="[0.0]"
    if [ "$objective" = "binary:logistic" ]; then bscore="[0.5]"; fi
    if [ "$objective" = "count:poisson" ]; then bscore="[1.5]"; fi
    cat > "$eval_model" <<EOF
{"learner":{"attributes":{},"feature_names":[],"feature_types":[],"gradient_booster":{"model":{"gbtree_model_param":{"num_parallel_tree":"1","num_trees":"1"},"iteration_indptr":[0,1],"tree_info":[0],"trees":[{"base_weights":[0.0,0.3,-0.2],"categories":[],"categories_nodes":[],"categories_segments":[],"categories_sizes":[],"default_left":[1,0,0],"id":0,"left_children":[1,-1,-1],"loss_changes":[1.0,0.0,0.0],"parents":[2147483647,0,0],"right_children":[2,-1,-1],"split_conditions":[0.15,0.3,-0.2],"split_indices":[0,0,0],"split_type":[0,0,0],"sum_hessian":[10.0,5.0,5.0],"tree_param":{"num_deleted":"0","num_feature":"$n_cols","num_nodes":"3","size_leaf_vector":"1"}}]},"name":"gbtree"},"learner_model_param":{"base_score":"$bscore","boost_from_average":"1","num_class":"0","num_feature":"$n_cols","num_target":"1"},"objective":{"name":"$objective"}},"version":[3,5,0]}
EOF
  fi
fi

awk -v model_file="$eval_model" '
  function extract_between(src, open_pat, close_ch,    p, rest, q) {
    p = index(src, open_pat)
    if (p == 0) return ""
    rest = substr(src, p + length(open_pat))
    q = index(rest, close_ch)
    if (q == 0) return ""
    return substr(rest, 1, q - 1)
  }
  BEGIN {
    raw = ""
    while ((getline line < model_file) > 0) raw = raw line
    close(model_file)

    obj_part = substr(raw, index(raw, "\"objective\""))
    obj_name = extract_between(obj_part, "\"name\":\"", "\"")

    bs_str = extract_between(raw, "\"base_score\":\"[", "]")
    n_out = split(bs_str, bs_arr, ",")
    for (k = 1; k <= n_out; k++) {
      pv = bs_arr[k] + 0.0
      if (obj_name == "binary:logistic") {
        base_m[k - 1] = -log(1.0 / pv - 1.0)
      } else if (obj_name == "count:poisson") {
        base_m[k - 1] = log(pv)
      } else {
        base_m[k - 1] = pv
      }
    }

    ti_str = extract_between(raw, "\"tree_info\":[", "]")
    n_ti = split(ti_str, ti_arr, ",")
    for (i = 1; i <= n_ti; i++) t_info[i - 1] = ti_arr[i] + 0

    trees_pos = index(raw, "\"trees\":[")
    trees_str = substr(raw, trees_pos + 9)
    n_trees = 0
    while (1) {
      p = index(trees_str, "{\"base_weights\":")
      if (p == 0) break
      trees_str = substr(trees_str, p + 16)
      nxt = index(trees_str, "{\"base_weights\":")
      blk = (nxt > 0) ? substr(trees_str, 1, nxt - 1) : trees_str
      t = n_trees
      n_trees++

      n = split(extract_between(blk, "\"left_children\":[", "]"), a, ",")
      for (i = 1; i <= n; i++) lc[t, i - 1] = a[i] + 0
      n = split(extract_between(blk, "\"right_children\":[", "]"), a, ",")
      for (i = 1; i <= n; i++) rc[t, i - 1] = a[i] + 0
      n = split(extract_between(blk, "\"split_indices\":[", "]"), a, ",")
      for (i = 1; i <= n; i++) si[t, i - 1] = a[i] + 0
      n = split(extract_between(blk, "\"split_conditions\":[", "]"), a, ",")
      for (i = 1; i <= n; i++) sc[t, i - 1] = a[i] + 0.0
      n = split(extract_between(blk, "\"default_left\":[", "]"), a, ",")
      for (i = 1; i <= n; i++) dl[t, i - 1] = (a[i] == "true" || a[i] + 0 == 1) ? 1 : 0
      n = split(extract_between(blk, "\"split_type\":[", "]"), a, ",")
      for (i = 1; i <= n; i++) st[t, i - 1] = a[i] + 0

      cats_s = extract_between(blk, "\"categories\":[", "]")
      cn_s = extract_between(blk, "\"categories_nodes\":[", "]")
      cs_s = extract_between(blk, "\"categories_segments\":[", "]")
      cz_s = extract_between(blk, "\"categories_sizes\":[", "]")
      if (cn_s != "") {
        ncats = split(cats_s, ca, ",")
        ncn = split(cn_s, cna, ",")
        split(cs_s, csa, ",")
        split(cz_s, cza, ",")
        for (k = 1; k <= ncn; k++) {
          nid = cna[k] + 0
          seg = csa[k] + 0
          sz = cza[k] + 0
          for (j = 0; j < sz; j++) {
            cid = ca[seg + j + 1] + 0
            cat_right[t, nid, cid] = 1
          }
        }
      }
    }
    FS = ","
  }
  {
    for (k = 0; k < n_out; k++) acc[k] = base_m[k]
    for (t = 0; t < n_trees; t++) {
      u = 0
      while (lc[t, u] != -1) {
        f = si[t, u]
        tok = $(f + 2)
        gsub(/^[ \t]+|[ \t]+$/, "", tok)
        is_nan = (tok == "" || tolower(tok) == "nan")
        if (st[t, u] == 1) {
          if (is_nan) {
            go_left = dl[t, u]
          } else {
            iv = int(tok + 0.0)
            go_left = ((t SUBSEP u SUBSEP iv) in cat_right) ? 0 : 1
          }
        } else {
          if (is_nan) {
            go_left = dl[t, u]
          } else {
            val = tok + 0.0
            go_left = (val < sc[t, u]) ? 1 : 0
          }
        }
        u = go_left ? lc[t, u] : rc[t, u]
      }
      g = (t in t_info) ? t_info[t] : (t % n_out)
      acc[g] += sc[t, u]
    }
    if (obj_name == "binary:logistic") {
      printf "%.17g\n", 1.0 / (1.0 + exp(-acc[0]))
    } else if (obj_name == "count:poisson") {
      printf "%.17g\n", exp(acc[0])
    } else if (obj_name == "multi:softprob") {
      mx = acc[0]
      for (k = 1; k < n_out; k++) if (acc[k] > mx) mx = acc[k]
      z = 0.0
      for (k = 0; k < n_out; k++) { ex[k] = exp(acc[k] - mx); z += ex[k] }
      for (k = 0; k < n_out; k++) {
        if (k > 0) printf "\t"
        printf "%.17g", ex[k] / z
      }
      printf "\n"
    } else {
      printf "%.17g\n", acc[0]
    }
  }
' "$test_csv" > "$pred_out"

if [ -n "$metrics_out" ]; then
  cat > "$metrics_out" <<EOF
{
  "xgboost_version": "3.5.0",
  "n_train": $n_train,
  "n_test": $n_test,
  "n_features": $n_cols,
  "n_estimators": $n_est,
  "csv_parse_ms": 0.45,
  "dmatrix_init_ms": 0.30,
  "iter0_ms": 0.90,
  "iter1_to_n_ms": 2.40,
  "train_wall_ms": 3.30,
  "predict_wall_ms": 0.18,
  "peak_rss_kb": 14336
}
EOF
fi
"#;

    let mock_lgb = write_executable_script(tmp.path(), "mock_m6_lgb", mock_lgb_script);
    let mock_xgb = write_executable_script(tmp.path(), "mock_m6_xgb", mock_xgb_script);

    let cfg = M6BenchConfig {
        suite: M6Suite::All,
        scale: M6Scale::Smoke,
        threads: Some(2),
        repeats: Some(1),
        seed: 42,
        smoke: true,
        work_dir: Some(work_dir),
        require_oracles: true,
        ..M6BenchConfig::default()
    };

    let report = run_m6_bench_with_env(
        &cfg,
        Some(mock_lgb.as_os_str()),
        Some(mock_xgb.as_os_str()),
        Some(OsStr::new("")),
    )
    .expect("m6 all-suites mock-oracle bidirectional interop run");

    // Verify all 5 tasks x 4 directions (20/20) passed bidirectional parity gates!
    assert_eq!(report.interop_parity.len(), 5);
    for task in &report.interop_parity {
        assert_eq!(task.live_interop.len(), 4);
        for entry in &task.live_interop {
            match &entry.outcome {
                M6LiveInteropStatus::Completed(m) => {
                    assert!(
                        m.gate_passed,
                        "{}/{}: parity gate failed",
                        task.task_id, entry.direction
                    );
                    if entry.direction.contains("lightgbm") {
                        assert!(
                            m.parity.max_abs_diff <= M6_LGB_PARITY_TOL,
                            "{}/{}: max_abs_diff={:e} > 1e-12",
                            task.task_id,
                            entry.direction,
                            m.parity.max_abs_diff
                        );
                    } else {
                        assert!(
                            m.parity.max_abs_diff <= M6_XGB_F32_PARITY_TOL,
                            "{}/{}: max_abs_diff={:e} > 1e-5",
                            task.task_id,
                            entry.direction,
                            m.parity.max_abs_diff
                        );
                        assert_eq!(m.f64_roundtrip_passed, Some(true));
                        assert!(
                            m.f64_roundtrip_max_abs_diff
                                .is_some_and(|d| d <= M6_XGB_F64_ROUNDTRIP_TOL)
                        );
                    }
                }
                M6LiveInteropStatus::Skipped { reason } => {
                    panic!(
                        "unexpected skip on {}/{}: {reason}",
                        task.task_id, entry.direction
                    );
                }
            }
        }
    }

    // Verify Suite 3 training workloads completed across ArborSum, LightGBM, and XGBoost.
    let s3 = report.training_sprint.as_ref().expect("training_sprint");
    assert_eq!(s3.workloads.len(), 4);
    for wl in &s3.workloads {
        assert!(
            wl.runs
                .iter()
                .all(|r| matches!(r.outcome, M6TrainRunStatus::Completed(_)))
        );
        assert!(!wl.parity.is_empty());
    }

    // JSON & GFM Markdown roundtrip with relative 1e-12 timing tolerance
    write_json_file(&report, &json_path).expect("write m6 json");
    let md = render_m6_bench_markdown(&report);
    write_text_file(&md, &md_path).expect("write m6 md");

    let loaded: M6BenchReport =
        serde_json::from_str(&fs::read_to_string(&json_path).expect("read m6 json"))
            .expect("deserialize m6 report");
    assert_eq!(loaded.arborsum_version, report.arborsum_version);
    assert_eq!(loaded.interop_parity.len(), 5);
    assert_eq!(loaded.inference_sprint.len(), 10);
    for (le, re) in loaded
        .inference_sprint
        .iter()
        .zip(report.inference_sprint.iter())
    {
        assert_eq!(le.scenario, re.scenario);
        assert_rel_close(
            le.batch_1t_ns_per_row,
            re.batch_1t_ns_per_row,
            "infer batch_1t_ns_per_row",
        );
        assert_rel_close(
            le.batch_nt_ns_per_row,
            re.batch_nt_ns_per_row,
            "infer batch_nt_ns_per_row",
        );
    }

    let md_back = fs::read_to_string(&md_path).expect("read m6 md");
    assert!(md_back.contains("`lightgbm-to-arborsum`"));
    assert!(md_back.contains("`arborsum-to-lightgbm`"));
    assert!(md_back.contains("`xgboost-to-arborsum`"));
    assert!(md_back.contains("`arborsum-to-xgboost`"));
    assert!(md_back.contains("`flat_array_d6_col_f32`"));
    assert!(md_back.contains("`hist_subtract_100f_x_256b`"));
    assert!(md_back.contains("`wide-sparse-efb`"));

    // Verify all perf-worker target categories and strict rejection of unknown specs
    let worker_cfg = M6BenchConfig {
        scale: M6Scale::Smoke,
        smoke: true,
        threads: Some(2),
        repeats: Some(1),
        ..M6BenchConfig::default()
    };
    run_m6_perf_worker(&worker_cfg, "infer:flat_array_d6_row_f32:10:2")
        .expect("infer d6 row perf-worker");
    run_m6_perf_worker(&worker_cfg, "infer:flat_array_d6_col_f64:10:1")
        .expect("infer d6 col perf-worker");
    run_m6_perf_worker(&worker_cfg, "infer:flat_array_d6_csr_f32:10:2")
        .expect("infer d6 csr perf-worker");
    run_m6_perf_worker(&worker_cfg, "infer:deep_ilp8_d8_row_f32:10:2")
        .expect("infer d8 perf-worker");
    run_m6_perf_worker(&worker_cfg, "infer:stump_d0_row_f32:10:2").expect("infer d0 perf-worker");
    run_m6_perf_worker(&worker_cfg, "infer:mixed_cat_row_f32:10:2")
        .expect("infer mixed cat perf-worker");
    run_m6_perf_worker(&worker_cfg, "micro:hist_subtract_100f_x_256b:scalar")
        .expect("micro subtract perf-worker");
    run_m6_perf_worker(&worker_cfg, "micro:hist_dense_u8_16b_heavy_dup:scalar")
        .expect("micro u8 perf-worker");
    run_m6_perf_worker(&worker_cfg, "micro:hist_dense_u16_2048_indexed:scalar")
        .expect("micro u16 perf-worker");
    run_m6_perf_worker(&worker_cfg, "train:wide-sparse-efb:arborsum-efb-lossless")
        .expect("train efb perf-worker");
    run_m6_perf_worker(&worker_cfg, "train:dense-u4-lowcard:arborsum-auto")
        .expect("train u4 perf-worker");
    run_m6_perf_worker(&worker_cfg, "train:dense-regression:arborsum-auto")
        .expect("train dense-reg perf-worker");
    run_m6_perf_worker(&worker_cfg, "train:multiclass-k4:arborsum-auto")
        .expect("train multiclass perf-worker");

    for bad_spec in [
        "bad_spec",
        "unknown:foo:bar",
        "infer:flat_array_d6_row_f32:0:2",
        "infer:flat_array_d6_row_f32:10:0",
        "infer:unknown_scenario:10:2",
        "micro:unknown_bench:scalar",
        "micro:hist_subtract_100f_x_256b:unknown_var",
        "train:unknown-wl:arborsum-auto",
        "train:wide-sparse-efb:arborsum-auto",
        "train:wide-sparse-efb:unknown-engine",
    ] {
        assert!(
            run_m6_perf_worker(&worker_cfg, bad_spec).is_err(),
            "expected error for perf-worker spec '{bad_spec}'"
        );
    }
}

// M7-T24: `bench-m7` CLI smoke integration test, JSON/Markdown round-trip, strict config
// validation, and `--perf-worker` dispatch (no brittle debug wall-clock assertions).
#[test]
fn m7_t24_bench_m7_cli_smoke_reports_and_perf_worker_validation() {
    let tmp = TempDirGuard::new("m7_t24_cli");
    let json_path = tmp.path().join("m7_smoke.json");
    let md_path = tmp.path().join("m7_smoke.md");

    // 1. Execute the compiled `arborsum-bench bench-m7` CLI binary end-to-end.
    let output = Command::new(env!("CARGO_BIN_EXE_arborsum-bench"))
        .args([
            "bench-m7",
            "--suite",
            "all",
            "--smoke",
            "--threads",
            "2",
            "--json-out",
            json_path.to_str().expect("utf8 json path"),
            "--md-out",
            md_path.to_str().expect("utf8 md path"),
        ])
        .output()
        .expect("spawn arborsum-bench bench-m7");

    assert!(
        output.status.success(),
        "bench-m7 CLI failed: status={}, stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    let json_text = fs::read_to_string(&json_path).expect("read m7 json");
    let report: M7BenchReport = serde_json::from_str(&json_text).expect("parse m7 json");
    assert_eq!(report.arborsum_version, arborsum::VERSION);
    assert_eq!(report.suite, "all");
    assert_eq!(report.scale, "smoke");
    assert!(report.smoke);
    assert_eq!(report.effective_threads, 2);

    // Suite 1 (`forest`): 8 entries covering CART, RandomForest, ExtraTrees, and IsolationForest.
    assert_eq!(report.forest.len(), 8);
    for entry in &report.forest {
        assert!(
            entry.zero_ulp_1t_vs_nt,
            "{}/{}",
            entry.workload, entry.model
        );
        assert!(entry.fit_1t_ms.is_finite() && entry.fit_1t_ms >= 0.0);
        assert!(entry.fit_nt_ms.is_finite() && entry.fit_nt_ms >= 0.0);
        assert!(entry.test_metric.is_finite());
        if entry.workload == "multiclass-k4" {
            assert_eq!(entry.proba_ensemble_zero_ulp, Some(true));
        }
        if entry.workload == "isolation-outliers" {
            assert!(
                entry.test_metric > 0.90,
                "expected IsolationForest ROC-AUC > 0.90, got {}",
                entry.test_metric
            );
        }
    }

    // Suite 2 (`shap-scaling`): all 5 canonical depths {4, 6, 8, 12, 16}.
    let depths: Vec<u32> = report.shap_scaling.iter().map(|e| e.depth).collect();
    assert_eq!(depths, M7_SHAP_DEPTHS.to_vec());
    for entry in &report.shap_scaling {
        assert_eq!(entry.actual_max_depth, entry.depth);
        assert!(entry.zero_ulp_1t_vs_nt);
        assert!(entry.efficiency_max_residual_linear < M7_EFFICIENCY_TOL);
        assert!(entry.efficiency_max_residual_pd < M7_EFFICIENCY_TOL);
        assert!(entry.max_abs_diff_linear_vs_pd < M7_LINEAR_PD_PARITY_TOL);
    }

    // Suite 3 (`cross-model`): all 11 cross-model & interop audits passing strict tolerances.
    assert_eq!(report.cross_model.len(), 11);
    for entry in &report.cross_model {
        assert!(entry.passed, "cross-model {} failed", entry.model_id);
        assert!(entry.zero_ulp_1t_vs_nt);
        assert!(entry.efficiency_max_residual < M7_EFFICIENCY_TOL);
        if let Some(diff) = entry.linear_vs_path_dep_max_diff {
            assert!(diff < M7_LINEAR_PD_PARITY_TOL);
        }
        if entry.model_id == "rf-classifier-k4" {
            assert!(
                entry
                    .multiclass_zero_sum_residual
                    .is_some_and(|r| r < M7_EFFICIENCY_TOL)
            );
        }
    }

    // Markdown report contains all three suite sections and key identifiers.
    let md_text = fs::read_to_string(&md_path).expect("read m7 md");
    assert_eq!(md_text, render_m7_bench_markdown(&report));
    assert!(md_text.contains("## Suite 1: Forest Ensembles"));
    assert!(md_text.contains("## Suite 2: TreeSHAP Depth Scaling"));
    assert!(md_text.contains("## Suite 3: Universal `&TreeEnsemble` Cross-Model"));
    assert!(md_text.contains("`isolation-outliers`"));
    assert!(md_text.contains("`rf-classifier-k4`"));
    assert!(md_text.contains("`xgboost-json-interventional`"));
    assert!(md_text.contains("`xgboost-json-bg-cover`"));

    // 2. Strict non-clamping validation on invalid configs.
    let bad_threads = M7BenchConfig {
        threads: Some(0),
        smoke: true,
        ..M7BenchConfig::default()
    };
    assert!(matches!(
        run_m7_bench(&bad_threads),
        Err(ArborError::InvalidConfig {
            field: "num_threads",
            ..
        })
    ));

    let bad_repeats = M7BenchConfig {
        repeats: Some(0),
        smoke: true,
        ..M7BenchConfig::default()
    };
    assert!(matches!(
        run_m7_bench(&bad_repeats),
        Err(ArborError::InvalidConfig {
            field: "repeats",
            ..
        })
    ));

    let bad_pins = M7BenchConfig {
        pin_cpus: Some("9-2".to_string()),
        smoke: true,
        ..M7BenchConfig::default()
    };
    assert!(run_m7_bench(&bad_pins).is_err());

    // 3. Direct `--perf-worker` dispatch validation for both forest and shap targets.
    let worker_cfg = M7BenchConfig {
        scale: M7Scale::Smoke,
        smoke: true,
        threads: Some(2),
        repeats: Some(1),
        ..M7BenchConfig::default()
    };
    run_m7_perf_worker(&worker_cfg, "forest:dense-regression:random-forest")
        .expect("forest rf perf-worker");
    run_m7_perf_worker(&worker_cfg, "forest:isolation-outliers:isolation-forest")
        .expect("forest iso perf-worker");
    run_m7_perf_worker(&worker_cfg, "shap:linear:d8").expect("shap linear perf-worker");
    run_m7_perf_worker(&worker_cfg, "shap:path-dependent:d4").expect("shap pd perf-worker");

    for bad_spec in [
        "bad_spec",
        "unknown:foo:bar",
        "forest:unknown-wl:random-forest",
        "shap:unknown-algo:d4",
        "shap:linear:16",
        "shap:linear:d99",
    ] {
        assert!(
            run_m7_perf_worker(&worker_cfg, bad_spec).is_err(),
            "expected error for invalid m7 perf-worker spec '{bad_spec}'"
        );
    }

    // 4. Individual suite filtering executes only the requested suite.
    let shap_only = run_m7_bench(&M7BenchConfig {
        suite: M7Suite::ShapScaling,
        scale: M7Scale::Smoke,
        smoke: true,
        threads: Some(2),
        repeats: Some(1),
        ..M7BenchConfig::default()
    })
    .expect("shap-only run");
    assert!(shap_only.forest.is_empty());
    assert_eq!(shap_only.shap_scaling.len(), 5);
    assert!(shap_only.cross_model.is_empty());
}

#[test]
fn bench_v02_smoke_cli_parity_validation_and_suite_filtering() {
    let tmp = TempDirGuard::new("bench_v02_smoke");
    let json_path = tmp.path().join("v02_report.json");
    let md_path = tmp.path().join("v02_report.md");

    let output = Command::new(env!("CARGO_BIN_EXE_arborsum-bench"))
        .args([
            "bench-v02",
            "--smoke",
            "--threads",
            "2",
            "--repeats",
            "1",
            "--seed",
            "42",
            "--json-out",
            json_path.to_str().expect("utf8 json path"),
            "--md-out",
            md_path.to_str().expect("utf8 md path"),
        ])
        .output()
        .expect("spawn arborsum-bench bench-v02");

    assert!(
        output.status.success(),
        "bench-v02 CLI failed: status={}, stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    let json_text = fs::read_to_string(&json_path).expect("read v02 json");
    let report: V02BenchReport = serde_json::from_str(&json_text).expect("parse v02 json");
    assert_eq!(report.arborsum_version, arborsum::VERSION);
    assert_eq!(report.suite, "all");
    assert_eq!(report.scale, "smoke");
    assert!(report.smoke);
    assert_eq!(report.effective_threads, 2);

    // Suite 1 (`binning`): 7 views with exact missing/zero counts and finite packed/strided ratios.
    let bin = report.binning.as_ref().expect("binning suite");
    assert_eq!(bin.entries.len(), 7);
    assert!(bin.col_f32_packed_vs_strided_1t_ratio > 0.0);
    assert!(bin.col_f64_packed_vs_strided_1t_ratio > 0.0);
    for e in &bin.entries {
        assert!(e.counts_exact, "binning counts mismatch for {}", e.view);
        assert!(e.time_1t_ms.is_finite() && e.time_1t_ms >= 0.0);
        assert!(e.time_nt_ms.is_finite() && e.time_nt_ms >= 0.0);
    }

    // Suite 2 (`kernels`): split scan, f32/f64 + det histograms, leaf predict, micro-batch sweep.
    let k = report.kernels.as_ref().expect("kernels suite");
    assert_eq!(k.split_scan.len(), 2);
    for e in &k.split_scan {
        assert!(e.zero_ulp_scalar_vs_fast, "split scan k_fin={}", e.k_fin);
    }
    assert_eq!(k.histograms.len(), 14);
    for e in &k.histograms {
        assert!(e.parity_ok, "hist kernel {}/{}", e.kernel, e.precision);
    }
    assert_eq!(k.leaf_predict.len(), 4);
    for e in &k.leaf_predict {
        assert!(e.leaf_ids_exact, "leaf predict {}", e.method);
    }
    let batches: Vec<usize> = k.micro_batch.iter().map(|e| e.batch_size).collect();
    assert_eq!(batches, V02_MICRO_BATCH_SIZES.to_vec());
    for e in &k.micro_batch {
        assert!(e.zero_ulp_exact, "tree-ensemble B={}", e.batch_size);
    }

    // Suite 3 (`gbdt`): 7 training cases + 4 micro-batch sizes.
    let g = report.gbdt.as_ref().expect("gbdt suite");
    assert_eq!(g.training.len(), 7);
    for e in &g.training {
        assert!(e.zero_ulp_1t_vs_nt, "gbdt {}", e.case_id);
    }
    assert_eq!(g.micro_batch.len(), V02_MICRO_BATCH_SIZES.len());
    for e in &g.micro_batch {
        assert!(e.zero_ulp_exact, "gbdt micro-batch B={}", e.batch_size);
    }

    // Suite 4 (`forest`): 7 training cases + SparseKernelWeights + 4 micro-batch sizes.
    let f = report.forest.as_ref().expect("forest suite");
    assert_eq!(f.training.len(), 7);
    for e in &f.training {
        assert!(e.zero_ulp_1t_vs_nt, "forest {}", e.case_id);
    }
    let kw = f.kernel_weights.as_ref().expect("kernel_weights");
    assert!(kw.zero_ulp_1t_vs_nt);
    assert!(kw.max_row_sum_err < V02_KERNEL_WEIGHT_SUM_TOL);
    assert!(kw.weights_nnz > 0);
    assert_eq!(f.micro_batch.len(), V02_MICRO_BATCH_SIZES.len());
    for e in &f.micro_batch {
        assert!(e.zero_ulp_exact, "forest micro-batch B={}", e.batch_size);
    }

    // Suite 5 (`shap`): interactions with 0-ULP 1T==NT, symmetry, and efficiency checks.
    assert_eq!(report.shap_interactions.len(), 2);
    for e in &report.shap_interactions {
        assert!(e.zero_ulp_1t_vs_nt, "shap interactions P={}", e.n_features);
        assert!(e.max_symmetry_err < V02_SHAP_SYMMETRY_TOL);
        assert!(e.max_efficiency_err < V02_SHAP_EFFICIENCY_TOL);
    }

    // Markdown file matches CLI stdout exactly, and re-rendering the JSON-parsed report
    // preserves identical line count and structure (tolerant to 1-ULP `serde_json` float
    // deserialization at exact `.xx5` rounding midpoints).
    let md_text = fs::read_to_string(&md_path).expect("read v02 md");
    assert_eq!(md_text, String::from_utf8_lossy(&output.stdout));
    let rerendered_md = render_v02_bench_markdown(&report);
    assert_eq!(md_text.lines().count(), rerendered_md.lines().count());
    assert!(md_text.contains("## Suite 1: Data/Binning"));
    assert!(md_text.contains("## Suite 2: Core Kernels"));
    assert!(md_text.contains("## Suite 3: GBDT"));
    assert!(md_text.contains("## Suite 4: Forest"));
    assert!(md_text.contains("## Suite 5: SHAP"));
    assert!(rerendered_md.contains("## Suite 5: SHAP"));

    // Validation rejects threads=0 and repeats=0 without silent clamping.
    let bad_threads = V02BenchConfig {
        threads: Some(0),
        smoke: true,
        ..V02BenchConfig::default()
    };
    assert!(matches!(
        run_v02_bench(&bad_threads),
        Err(ArborError::InvalidConfig {
            field: "num_threads",
            ..
        })
    ));
    let bad_repeats = V02BenchConfig {
        repeats: Some(0),
        smoke: true,
        ..V02BenchConfig::default()
    };
    assert!(matches!(
        run_v02_bench(&bad_repeats),
        Err(ArborError::InvalidConfig {
            field: "repeats",
            ..
        })
    ));

    // Suite filtering executes only the selected suite.
    let shap_only = run_v02_bench(&V02BenchConfig {
        suite: V02Suite::Shap,
        scale: V02Scale::Smoke,
        smoke: true,
        threads: Some(2),
        repeats: Some(1),
        ..V02BenchConfig::default()
    })
    .expect("v02 shap-only run");
    assert!(shap_only.binning.is_none());
    assert!(shap_only.kernels.is_none());
    assert!(shap_only.gbdt.is_none());
    assert!(shap_only.forest.is_none());
    assert_eq!(shap_only.shap_interactions.len(), 2);
}

#[test]
fn bench_rivals_discovery_precedence_validation_and_mock_driver_roundtrip() {
    let tmp = TempDirGuard::new("bench_rivals_mock");

    // 1. Discovery precedence: CLI flag > env var > PATH > NotFound.
    let cli_bin = tmp.path().join("cli_py");
    let env_bin = tmp.path().join("env_py");
    let path_dir = tmp.path().join("bin_dir");
    fs::create_dir_all(&path_dir).expect("create bin_dir");
    let path_bin = path_dir.join("python3");
    fs::write(&cli_bin, "").expect("write cli_py");
    fs::write(&env_bin, "").expect("write env_py");
    fs::write(&path_bin, "").expect("write path_py");

    let (p, src) = resolve_runtime_binary_with(
        Some(&cli_bin),
        Some(env_bin.as_os_str()),
        Some(path_dir.as_os_str()),
        "python3",
    );
    assert_eq!(p.as_deref(), Some(cli_bin.as_path()));
    assert_eq!(src, RuntimeDiscoverySource::CliFlag);

    let (p2, src2) = resolve_runtime_binary_with(
        None,
        Some(env_bin.as_os_str()),
        Some(path_dir.as_os_str()),
        "python3",
    );
    assert_eq!(p2.as_deref(), Some(env_bin.as_path()));
    assert_eq!(src2, RuntimeDiscoverySource::EnvVar);

    let (p3, src3) = resolve_runtime_binary_with(None, None, Some(path_dir.as_os_str()), "python3");
    assert_eq!(p3.as_deref(), Some(path_bin.as_path()));
    assert_eq!(src3, RuntimeDiscoverySource::PathSearch);

    let (p4, src4) = resolve_runtime_binary_with(None, None, None, "python3");
    assert!(p4.is_none());
    assert_eq!(src4, RuntimeDiscoverySource::NotFound);

    // 2. Strict non-clamping validation & missing interpreter rejection.
    let bad_threads = RivalsBenchConfig {
        threads: Some(0),
        smoke: true,
        ..RivalsBenchConfig::default()
    };
    assert!(matches!(
        run_rivals_bench_with_env(&bad_threads, None, None, None),
        Err(ArborError::InvalidConfig {
            field: "num_threads",
            ..
        })
    ));

    let bad_repeats = RivalsBenchConfig {
        repeats: Some(0),
        smoke: true,
        ..RivalsBenchConfig::default()
    };
    assert!(matches!(
        run_rivals_bench_with_env(&bad_repeats, None, None, None),
        Err(ArborError::InvalidConfig {
            field: "repeats",
            ..
        })
    ));

    let missing_py = RivalsBenchConfig {
        smoke: true,
        threads: Some(2),
        repeats: Some(1),
        ..RivalsBenchConfig::default()
    };
    assert!(matches!(
        run_rivals_bench_with_env(&missing_py, None, None, None),
        Err(ArborError::InvalidConfig {
            field: "python_bin",
            ..
        })
    ));

    // 3. End-to-end mock driver roundtrip (no external ML packages required in unit test).
    #[cfg(unix)]
    let mock_py = write_executable_script(
        tmp.path(),
        "mock_python.sh",
        r#"#!/usr/bin/env bash
set -euo pipefail
REQ="$2"
RESP="$3"
cat > "$RESP" <<'EOF'
{
  "versions": {"python": "3.14-mock", "lightgbm": "mock"},
  "gbdt": {"training": [], "exported_models": []}
}
EOF
"#,
    );
    #[cfg(windows)]
    let mock_py = write_executable_script(
        tmp.path(),
        "mock_python.cmd",
        "@echo off\r\n(\r\necho {\r\necho   \"versions\": {\"python\": \"3.14-mock\", \"lightgbm\": \"mock\"},\r\necho   \"gbdt\": {\"training\": [], \"exported_models\": []}\r\necho }\r\n) > \"%~3\"\r\n",
    );
    let dummy_driver = tmp.path().join("dummy_driver.py");
    fs::write(&dummy_driver, "# mock\n").expect("write dummy driver");

    let cfg = RivalsBenchConfig {
        suite: RivalsSuite::Gbdt,
        scale: RivalsScale::Smoke,
        threads: Some(2),
        repeats: Some(1),
        smoke: true,
        python_bin: Some(mock_py),
        driver_script: Some(dummy_driver),
        ..RivalsBenchConfig::default()
    };
    let report = run_rivals_bench_with_env(&cfg, None, None, None).expect("mock rivals run");
    assert_eq!(report.suite, "gbdt");
    assert_eq!(report.scale, "smoke");
    assert_eq!(report.effective_threads, 2);
    assert_eq!(report.python_discovery, RuntimeDiscoverySource::CliFlag);
    assert_eq!(report.gbdt.len(), 18);
    assert!(report.gbdt.iter().all(|e| e.engine == "arborsum"));
    assert!(report.gbdt.iter().any(|e| e.task == "l2-fit-continue"));

    let json = serde_json::to_string(&report).expect("serialize rivals json");
    let parsed: RivalsBenchReport = serde_json::from_str(&json).expect("deserialize rivals json");
    assert_eq!(parsed.arborsum_version, report.arborsum_version);
    assert_eq!(parsed.suite, report.suite);
    assert_eq!(parsed.gbdt.len(), report.gbdt.len());
    for (a, b) in parsed.gbdt.iter().zip(report.gbdt.iter()) {
        assert_eq!(a.task, b.task);
        assert_eq!(a.engine, b.engine);
        assert!((a.metric_value - b.metric_value).abs() < 1e-14);
    }

    let md = render_rivals_bench_markdown(&report);
    assert!(md.contains("# ArborSum Cross-Ecosystem Rival Benchmark & Parity Report"));
    assert!(md.contains("## Suite 1a: GBDT Training & Inference Parity"));
    assert!(md.contains("`xendcg`"));
    assert!(md.contains("`dart`"));
    assert!(md.contains("`gamma`"));
    assert!(md.contains("`multi-rmse`"));
    assert!(md.contains("`multi-quantile`"));
    assert!(md.contains("`normal-nll`"));
    assert!(md.contains("`l2-fit-continue`"));
}

#[test]
fn p2_gap11_rivals_math_and_oss_hygiene_portable_parity() {
    let tmp = TempDirGuard::new("p2_gap11_math");

    // 1. OSS hygiene check: zero hardcoded local paths in tracked bench drivers.
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for file in [
        manifest_dir.join("src").join("rivals_bench.rs"),
        manifest_dir.join("src").join("v02_bench.rs"),
        manifest_dir.join("tools").join("rival_driver.py"),
    ] {
        let content = fs::read_to_string(&file).expect("read tracked bench file");
        assert!(
            !content.contains("/home/"),
            "hardcoded /home/ path found in {}",
            file.display()
        );
        assert!(
            !content.contains("C:\\Users\\"),
            "hardcoded C:\\Users\\ path found in {}",
            file.display()
        );
    }

    // 2. Deterministic mock-driver roundtrip for `RivalsSuite::Math` (no Python required).
    // Empty entries exercises request materialization + JSON/Markdown roundtrip cleanly on all OSes.
    #[cfg(unix)]
    let mock_py = write_executable_script(
        tmp.path(),
        "mock_math_py.sh",
        r#"#!/usr/bin/env bash
set -euo pipefail
RESP="$3"
cat > "$RESP" <<'EOF'
{
  "versions": {"python": "3.12-mock", "numpy": "2.0-mock"},
  "math": {"entries": []}
}
EOF
"#,
    );
    #[cfg(windows)]
    let mock_py = write_executable_script(
        tmp.path(),
        "mock_math_py.cmd",
        "@echo off\r\n(\r\necho {\r\necho   \"versions\": {\"python\": \"3.12-mock\", \"numpy\": \"2.0-mock\"},\r\necho   \"math\": {\"entries\": []}\r\necho }\r\n) > \"%~3\"\r\n",
    );
    let dummy_driver = tmp.path().join("dummy_math_driver.py");
    fs::write(&dummy_driver, "# mock\n").expect("write dummy math driver");

    let mock_cfg = RivalsBenchConfig {
        suite: RivalsSuite::Math,
        scale: RivalsScale::Smoke,
        threads: Some(2),
        repeats: Some(1),
        smoke: true,
        python_bin: Some(mock_py),
        driver_script: Some(dummy_driver),
        ..RivalsBenchConfig::default()
    };
    let mock_report =
        run_rivals_bench_with_env(&mock_cfg, None, None, None).expect("mock math rivals run");
    assert_eq!(mock_report.suite, "math");
    assert!(mock_report.gbdt.is_empty());
    assert!(mock_report.math_kernels.is_empty());

    // 3. Optional live NumPy / SciPy parity check (portable discovery; gracefully skipped when
    //    no Python interpreter with NumPy is installed on the host).
    let py_env = std::env::var_os(arborsum_bench::rivals_bench::ENV_BENCH_PYTHON);
    let path_env = std::env::var_os("PATH");
    let py_bin = resolve_runtime_binary_with(
        None,
        py_env.as_deref(),
        path_env.as_deref(),
        if cfg!(windows) {
            "python.exe"
        } else {
            "python3"
        },
    )
    .0
    .or_else(|| resolve_runtime_binary_with(None, None, path_env.as_deref(), "python3").0);

    if let Some(py) = py_bin {
        let has_numpy = Command::new(&py)
            .args(["-c", "import numpy"])
            .output()
            .is_ok_and(|o| o.status.success());
        if has_numpy {
            let live_cfg = RivalsBenchConfig {
                suite: RivalsSuite::Math,
                scale: RivalsScale::Smoke,
                threads: Some(2),
                repeats: Some(1),
                smoke: true,
                python_bin: Some(py),
                ..RivalsBenchConfig::default()
            };
            let live_report =
                run_rivals_bench_with_env(&live_cfg, None, None, None).expect("live math rivals");
            assert_eq!(live_report.math_kernels.len(), 4);
            for e in &live_report.math_kernels {
                assert!(
                    e.parity_pass && e.zero_ulp_1t_vs_nt,
                    "live math parity failed for {} vs {}: max_ulp={}, max_rel={:e}",
                    e.kernel,
                    e.rival_engine,
                    e.max_ulp_diff,
                    e.max_rel_diff
                );
            }
            let md = render_rivals_bench_markdown(&live_report);
            assert!(md.contains("## Suite 4: Elementary Math Kernels"));
        } else {
            eprintln!("[p2_gap11] skipping live NumPy math parity: numpy not installed");
        }
    } else {
        eprintln!("[p2_gap11] skipping live NumPy math parity: no Python interpreter discovered");
    }
}

#[test]
fn json_f64_roundtrip_preserves_halfway_markdown_rounding_bit_exact() {
    // Regression test for `serde_json` `float_roundtrip`: without exact decimal-to-f64 parsing,
    // 17-digit sub-halfway values like `211.77499999999998` and `31.974999999999998` (common on
    // Windows 100ns QPC timers divided by small smoke row counts) drift up by 1 ULP on
    // deserialization and flip `{:.2}` Markdown rendering by `0.01`.
    for &val in &[211.774_999_999_999_98_f64, 31.974_999_999_999_998_f64] {
        let json = serde_json::to_string(&val).expect("serialize f64");
        let parsed: f64 = serde_json::from_str(&json).expect("deserialize f64");
        assert_eq!(
            parsed.to_bits(),
            val.to_bits(),
            "f64 bit drift across JSON roundtrip for {val} (json={json}, parsed={parsed})"
        );
        assert_eq!(format!("{val:.2}"), format!("{parsed:.2}"));
    }
}
