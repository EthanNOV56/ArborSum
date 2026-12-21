//! Structured JSON and GitHub-Flavored Markdown report rendering.

use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use arborsum_core::{ArborError, Result, SyntheticSpec, WorkloadKind, WorkloadScale};
use serde::{Deserialize, Serialize};

use crate::csv_io::write_dataset_csv_file;
use crate::env_manifest::{RunEnvironment, append_environment_markdown};
use crate::oracle::{
    GroundTruthEval, OracleCompareReport, OracleRunStatus, categorical_feature_indices, scale_slug,
};
use crate::perf::{PerfAvailability, read_self_peak_rss_kb};

/// Per-workload throughput, checksum, and optional CSV dump metrics from `generate`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenerateWorkloadReport {
    /// Canonical workload slug.
    pub workload: String,
    /// Task type (`"regression"` or `"binary"`).
    pub task: String,
    /// Scale tier slug.
    pub scale: String,
    /// PRNG seed.
    pub seed: u64,
    /// Row count.
    pub n_rows: usize,
    /// Feature column count.
    pub n_cols: usize,
    /// Zero-based categorical column indices.
    pub categorical_cols: Vec<usize>,
    /// Canonical 64-bit FNV-1a checksum (`0x{:016x}`).
    pub checksum_hex: String,
    /// In-memory dataset generation wall time in milliseconds.
    pub generate_ms: f64,
    /// Generation throughput in rows per second.
    pub rows_per_sec: f64,
    /// Generation throughput in feature cells per second.
    pub cells_per_sec: f64,
    /// Fraction of feature cells that are `NaN`.
    pub nan_fraction: f64,
    /// Fraction of feature cells that are exact `0.0`.
    pub zero_fraction: f64,
    /// Output CSV file path when `--out-dir` was provided.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub csv_path: Option<String>,
    /// Output CSV byte length when `--out-dir` was provided.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub csv_bytes: Option<u64>,
    /// CSV serialization wall time in milliseconds when `--out-dir` was provided.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub csv_write_ms: Option<f64>,
    /// Current process peak RSS (`VmHWM`) in KiB, when available.
    pub self_peak_rss_kb: Option<u64>,
}

/// Top-level structured report emitted by `arborsum-bench generate`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenerateReport {
    /// Workspace facade version (`arborsum::VERSION`).
    pub arborsum_version: String,
    /// Scale tier slug.
    pub scale: String,
    /// Deterministic PRNG seed.
    pub seed: u64,
    /// Runtime hardware, toolchain, and Git provenance manifest.
    #[serde(default)]
    pub environment: RunEnvironment,
    /// Per-workload generation summaries.
    pub workloads: Vec<GenerateWorkloadReport>,
}

/// Runs deterministic synthetic dataset generation across `workloads`, optionally writing CSVs.
pub fn run_generate(
    workloads: &[WorkloadKind],
    scale: WorkloadScale,
    seed: u64,
    out_dir: Option<&Path>,
) -> Result<GenerateReport> {
    if workloads.is_empty() {
        return Err(ArborError::InvalidConfig {
            field: "workloads",
            reason: "at least one workload must be selected".to_string(),
        });
    }

    if let Some(dir) = out_dir {
        std::fs::create_dir_all(dir).map_err(|err| ArborError::Io {
            context: "run_generate",
            message: format!("failed creating out-dir '{}': {err}", dir.display()),
        })?;
    }

    let mut entries = Vec::with_capacity(workloads.len());
    for &kind in workloads {
        let spec = SyntheticSpec::for_workload(kind, scale, seed);
        let t_gen = Instant::now();
        let dataset = spec.generate()?;
        let generate_ms = t_gen.elapsed().as_secs_f64() * 1000.0;
        let gen_secs = (generate_ms / 1000.0).max(1e-9);

        let checksum = dataset.checksum_u64();
        let total_cells = dataset.features.len().max(1) as f64;
        let nan_count = dataset.features.iter().filter(|v| v.is_nan()).count();
        let zero_count = dataset.features.iter().filter(|&&v| v == 0.0).count();

        let (csv_path, csv_bytes, csv_write_ms) = if let Some(dir) = out_dir {
            let path = dir.join(format!("{}.csv", kind.slug()));
            let t_csv = Instant::now();
            let bytes = write_dataset_csv_file(&dataset, &path)?;
            let ms = t_csv.elapsed().as_secs_f64() * 1000.0;
            (Some(path.display().to_string()), Some(bytes), Some(ms))
        } else {
            (None, None, None)
        };

        entries.push(GenerateWorkloadReport {
            workload: kind.slug().to_string(),
            task: if kind.is_binary() {
                "binary".to_string()
            } else {
                "regression".to_string()
            },
            scale: scale_slug(scale).to_string(),
            seed,
            n_rows: dataset.n_rows,
            n_cols: dataset.n_cols,
            categorical_cols: categorical_feature_indices(&dataset.feature_kinds),
            checksum_hex: format!("0x{checksum:016x}"),
            generate_ms,
            rows_per_sec: dataset.n_rows as f64 / gen_secs,
            cells_per_sec: (dataset.n_rows * dataset.n_cols) as f64 / gen_secs,
            nan_fraction: nan_count as f64 / total_cells,
            zero_fraction: zero_count as f64 / total_cells,
            csv_path,
            csv_bytes,
            csv_write_ms,
            self_peak_rss_kb: read_self_peak_rss_kb(),
        });
    }

    Ok(GenerateReport {
        arborsum_version: arborsum::VERSION.to_string(),
        scale: scale_slug(scale).to_string(),
        seed,
        environment: RunEnvironment::detect_default(),
        workloads: entries,
    })
}

/// Renders a [`GenerateReport`] as a GitHub-Flavored Markdown table.
pub fn render_generate_markdown(report: &GenerateReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# ArborSum Synthetic Workload Generation (v{}, scale=`{}`, seed=`{}`)\n",
        report.arborsum_version, report.scale, report.seed
    );
    append_environment_markdown(&mut out, &report.environment);
    out.push('\n');
    let _ = writeln!(
        out,
        "| Workload | Task | Shape | Checksum | Gen (ms) | Rows/s | NaN % | Zero % | CSV |"
    );
    let _ = writeln!(
        out,
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |"
    );

    for w in &report.workloads {
        let csv_cell = match (w.csv_bytes, w.csv_write_ms) {
            (Some(bytes), Some(ms)) => {
                format!("{:.2} MiB ({ms:.1} ms)", bytes as f64 / (1024.0 * 1024.0))
            }
            _ => "-".to_string(),
        };
        let _ = writeln!(
            out,
            "| `{}` | {} | {} x {} | `{}` | {:.2} | {:.0} | {:.2}% | {:.2}% | {} |",
            w.workload,
            w.task,
            w.n_rows,
            w.n_cols,
            w.checksum_hex,
            w.generate_ms,
            w.rows_per_sec,
            w.nan_fraction * 100.0,
            w.zero_fraction * 100.0,
            csv_cell
        );
    }

    out
}

/// Renders an [`OracleCompareReport`] as GitHub-Flavored Markdown summary tables.
pub fn render_oracle_compare_markdown(report: &OracleCompareReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# ArborSum Differential Oracle Comparison (v{})\n",
        report.arborsum_version
    );
    append_environment_markdown(&mut out, &report.environment);

    let depth_str = report
        .max_depth
        .map_or_else(|| "unconstrained".to_string(), |d| d.to_string());
    let pin_str = report.pin_cpus.as_deref().unwrap_or("unpinned");
    let _ = writeln!(
        out,
        "- **Config:** scale=`{}`, seed=`{}`, threads=`{}`, n_estimators=`{}`, lr=`{}`, num_leaves=`{}`, max_bin=`{}`, max_depth=`{}`, min_data_in_leaf=`{}`, min_child_weight=`{}`, reg_lambda=`{}`, deterministic=`{}`, pin_cpus=`{}`",
        report.scale,
        report.seed,
        report.threads,
        report.n_estimators,
        report.learning_rate,
        report.num_leaves,
        report.max_bin,
        depth_str,
        report.min_data_in_leaf,
        report.min_child_weight,
        report.reg_lambda,
        report.deterministic,
        pin_str
    );
    let _ = writeln!(
        out,
        "- **LightGBM:** `{}`",
        report.lightgbm_binary.as_deref().unwrap_or("not found")
    );
    let _ = writeln!(
        out,
        "- **XGBoost (`xgb_oracle`):** `{}`",
        report.xgboost_binary.as_deref().unwrap_or("not found")
    );
    if let Some(avail) = &report.perf_availability {
        let _ = writeln!(
            out,
            "- **`perf stat` Status:** {}",
            format_perf_availability(avail)
        );
    }
    out.push('\n');

    // Table 1: Accuracy, Timing, RSS
    let _ = writeln!(out, "## Oracle Quality, Timing & Peak RSS\n");
    let _ = writeln!(
        out,
        "| Workload | Engine | Status | Ground-Truth Metric | Train (ms) | Predict (ms) | Peak RSS (MiB) | XGB Phases (ms) |"
    );
    let _ = writeln!(
        out,
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |"
    );

    for wl in &report.workloads {
        for run in &wl.runs {
            match &run.outcome {
                OracleRunStatus::Completed(m) => {
                    let metric_str = match &m.eval {
                        GroundTruthEval::Regression(reg) => {
                            format!("RMSE={:.5} (R2={:.4})", reg.rmse, reg.r2)
                        }
                        GroundTruthEval::Binary(bin) => {
                            format!(
                                "LogLoss={:.5} (Acc={:.2}%)",
                                bin.logloss,
                                bin.accuracy * 100.0
                            )
                        }
                    };
                    let rss_str = m.peak_rss_kb.map_or_else(
                        || "-".to_string(),
                        |kb| format!("{:.2}", kb as f64 / 1024.0),
                    );
                    let phase_str = match &m.xgb_phases {
                        Some(p) => format!(
                            "csv={:.1}, dmat={:.1}, i0={:.1}, i1..n={:.1}",
                            p.csv_parse_ms, p.dmatrix_init_ms, p.iter0_ms, p.iter1_to_n_ms
                        ),
                        None => "-".to_string(),
                    };
                    let _ = writeln!(
                        out,
                        "| `{}` | `{}` | ok | {} | {:.2} | {:.2} | {} | {} |",
                        wl.workload,
                        run.engine.slug(),
                        metric_str,
                        m.train_wall_ms,
                        m.predict_wall_ms,
                        rss_str,
                        phase_str
                    );
                }
                OracleRunStatus::Skipped { reason } => {
                    let _ = writeln!(
                        out,
                        "| `{}` | `{}` | skipped | {} | - | - | - | - |",
                        wl.workload,
                        run.engine.slug(),
                        escape_md_cell(reason)
                    );
                }
            }
        }
    }

    // Table 2: Cross-Oracle Numerical Parity
    let has_parity = report.workloads.iter().any(|wl| !wl.parity.is_empty());
    if has_parity {
        let _ = writeln!(out, "\n## Cross-Oracle Numerical Parity\n");
        let _ = writeln!(
            out,
            "| Workload | Pair | Max Abs Diff | Mean Abs Diff | RMSE | Pearson r | Spearman rho |"
        );
        let _ = writeln!(out, "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |");
        for wl in &report.workloads {
            for p in &wl.parity {
                let _ = writeln!(
                    out,
                    "| `{}` | `{}` vs `{}` | {:.6e} | {:.6e} | {:.6e} | {:.6} | {:.6} |",
                    wl.workload,
                    p.lhs_engine.slug(),
                    p.rhs_engine.slug(),
                    p.metrics.max_abs_diff,
                    p.metrics.mean_abs_diff,
                    p.metrics.rmse,
                    p.metrics.pearson_r,
                    p.metrics.spearman_rho
                );
            }
        }
    }

    // Table 3: Hardware PMU Counters (when collected)
    let has_perf = report.workloads.iter().any(|wl| {
        wl.runs.iter().any(|r| {
            matches!(
                &r.outcome,
                OracleRunStatus::Completed(m) if m.perf_stat.is_some()
            )
        })
    });
    if has_perf {
        let _ = writeln!(
            out,
            "\n## Hardware PMU Counters (`perf stat -x, --no-scale`)\n"
        );
        let _ = writeln!(
            out,
            "| Workload | Engine | Cycles | Instructions | IPC | L1d Miss (Core) | LLC Miss | Branch Miss | Active PMUs |"
        );
        let _ = writeln!(
            out,
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"
        );
        for wl in &report.workloads {
            for run in &wl.runs {
                if let OracleRunStatus::Completed(m) = &run.outcome
                    && let Some(perf) = &m.perf_stat
                {
                    let active_pmus: Vec<&str> = perf
                        .per_pmu
                        .iter()
                        .filter(|(_, c)| c.cycles.is_some() || c.instructions.is_some())
                        .map(|(k, _)| k.as_str())
                        .collect();
                    let _ = writeln!(
                        out,
                        "| `{}` | `{}` | {} | {} | {} | {} | {} | {} | {} |",
                        wl.workload,
                        run.engine.slug(),
                        fmt_opt_u64(perf.totals.cycles),
                        fmt_opt_u64(perf.totals.instructions),
                        fmt_opt_f64(perf.derived.ipc, 3),
                        fmt_opt_pct(perf.derived.l1d_miss_rate_core),
                        fmt_opt_pct(perf.derived.cache_miss_rate),
                        fmt_opt_pct(perf.derived.branch_miss_rate),
                        if active_pmus.is_empty() {
                            "-".to_string()
                        } else {
                            active_pmus.join(", ")
                        }
                    );
                }
            }
        }
    }

    out
}

/// Serializes any `Serialize` report as pretty-printed JSON and writes it to `path`.
pub fn write_json_file<T: Serialize>(value: &T, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|err| ArborError::Io {
            context: "write_json_file",
            message: format!("failed creating parent dir '{}': {err}", parent.display()),
        })?;
    }
    let json = serde_json::to_string_pretty(value).map_err(|err| ArborError::InvalidData {
        context: "write_json_file",
        reason: format!("failed serializing JSON report: {err}"),
    })?;
    std::fs::write(path, format!("{json}\n")).map_err(|err| ArborError::Io {
        context: "write_json_file",
        message: format!("failed writing '{}': {err}", path.display()),
    })
}

/// Writes UTF-8 text (e.g. a rendered Markdown report) to `path`.
pub fn write_text_file(text: &str, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|err| ArborError::Io {
            context: "write_text_file",
            message: format!("failed creating parent dir '{}': {err}", parent.display()),
        })?;
    }
    std::fs::write(path, text).map_err(|err| ArborError::Io {
        context: "write_text_file",
        message: format!("failed writing '{}': {err}", path.display()),
    })
}

fn format_perf_availability(avail: &PerfAvailability) -> String {
    match avail {
        PerfAvailability::Available {
            paranoid_level,
            hybrid_pmus,
        } => {
            let p_str = paranoid_level.map_or_else(|| "unknown".to_string(), |l| l.to_string());
            let h_str = if hybrid_pmus.is_empty() {
                "non-hybrid".to_string()
            } else {
                hybrid_pmus.join(", ")
            };
            format!("available (`perf_event_paranoid={p_str}`, pmus: {h_str})")
        }
        PerfAvailability::BlockedByParanoid { level } => {
            format!("blocked by kernel (`perf_event_paranoid={level}`)")
        }
        PerfAvailability::Unavailable { reason } => {
            format!("unavailable ({reason})")
        }
    }
}

fn escape_md_cell(s: &str) -> String {
    s.replace('|', "\\|").replace('\n', " ")
}

fn fmt_opt_u64(v: Option<u64>) -> String {
    v.map_or_else(|| "-".to_string(), |n| n.to_string())
}

fn fmt_opt_f64(v: Option<f64>, decimals: usize) -> String {
    v.map_or_else(|| "-".to_string(), |n| format!("{n:.decimals$}"))
}

fn fmt_opt_pct(v: Option<f64>) -> String {
    v.map_or_else(|| "-".to_string(), |n| format!("{:.2}%", n * 100.0))
}
