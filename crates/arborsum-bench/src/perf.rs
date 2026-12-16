//! Wall-clock timing, peak RSS measurement, CPU affinity pinning, and Linux
//! hybrid-PMU `perf stat -x, --no-scale` execution and parsing.
//!
//! # Hybrid Intel PMU Discipline
//!
//! On hybrid CPUs with multiple PMU tiers (`cpu_core`, `cpu_atom`, `cpu_lowpower`):
//!
//! 1. `taskset -c <CPULIST>` MUST always wrap **outside** `perf stat`
//!    (`taskset -c <LIST> perf stat -x, --no-scale ... -- <cmd>`), never inside,
//!    so startup migration cannot trigger phantom counter extrapolation on idle tiers.
//! 2. `--no-scale` MUST always be passed to `perf stat -x,` so multi-tier core
//!    residency percentages are not mistakenly treated as hardware multiplexing.
//! 3. Missing or tier-unsupported events (`<not counted>`, `<not supported>`, e.g.
//!    `L1-dcache-load-misses` on atom/lowpower tiers) are recorded cleanly as `None`,
//!    and `l1d_miss_rate_core` is computed strictly over supported PMU tiers.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use arborsum_core::{ArborError, Result};
use serde::{Deserialize, Serialize};

/// Default hardware performance counters sampled by `perf stat -x, --no-scale`.
pub const DEFAULT_PERF_EVENTS: [&str; 8] = [
    "cycles",
    "instructions",
    "cache-references",
    "cache-misses",
    "L1-dcache-loads",
    "L1-dcache-load-misses",
    "branch-instructions",
    "branch-misses",
];

const HYBRID_PMU_NAMES: [&str; 3] = ["cpu_core", "cpu_atom", "cpu_lowpower"];
const GNU_TIME_BIN: &str = "/usr/bin/time";

static SCRATCH_NONCE: AtomicU64 = AtomicU64::new(0);

/// Result of preflight probing `perf stat` permissions and PMU topology.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum PerfAvailability {
    /// `perf stat` executed cleanly and returned counter data.
    Available {
        /// Parsed value of `/proc/sys/kernel/perf_event_paranoid`, if readable.
        paranoid_level: Option<i32>,
        /// Hybrid PMU device names detected under `/sys/bus/event_source/devices/`.
        hybrid_pmus: Vec<String>,
    },
    /// Unprivileged hardware PMU access is blocked by kernel `perf_event_paranoid`.
    BlockedByParanoid {
        /// Kernel `perf_event_paranoid` sysctl value.
        level: i32,
    },
    /// `perf` is missing, unsupported on this OS, or failed for another reason.
    Unavailable {
        /// Diagnostic explanation of why `perf stat` cannot run.
        reason: String,
    },
}

/// Hardware counter totals and derived ratios for a single PMU tier or summed view.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PerfEventCounts {
    /// Hardware CPU cycles.
    pub cycles: Option<u64>,
    /// Retired instructions.
    pub instructions: Option<u64>,
    /// Last-level / cache references.
    pub cache_references: Option<u64>,
    /// Last-level / cache misses.
    pub cache_misses: Option<u64>,
    /// L1 data-cache loads.
    pub l1d_loads: Option<u64>,
    /// L1 data-cache load misses.
    pub l1d_load_misses: Option<u64>,
    /// Retired branch instructions.
    pub branch_instructions: Option<u64>,
    /// Mispredicted branches.
    pub branch_misses: Option<u64>,
    /// Instructions per cycle (`instructions / cycles`).
    pub ipc: Option<f64>,
    /// L1d load miss rate (`l1d_load_misses / l1d_loads`) on this PMU.
    pub l1d_miss_rate: Option<f64>,
    /// Cache miss rate (`cache_misses / cache_references`).
    pub cache_miss_rate: Option<f64>,
    /// Branch misprediction rate (`branch_misses / branch_instructions`).
    pub branch_miss_rate: Option<f64>,
    /// Maximum `time_running_ns` reported across counted events on this PMU.
    pub time_running_ns: Option<u64>,
    /// Minimum `pct_enabled` reported across counted events on this PMU.
    pub min_pct_enabled: Option<f64>,
}

impl PerfEventCounts {
    fn recompute_ratios(&mut self) {
        self.ipc = ratio(self.instructions, self.cycles);
        self.l1d_miss_rate = ratio(self.l1d_load_misses, self.l1d_loads);
        self.cache_miss_rate = ratio(self.cache_misses, self.cache_references);
        self.branch_miss_rate = ratio(self.branch_misses, self.branch_instructions);
    }
}

/// Top-level derived hardware efficiency ratios across all active PMU tiers.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PerfDerivedMetrics {
    /// Total instructions per cycle (`totals.instructions / totals.cycles`).
    pub ipc: Option<f64>,
    /// P-core (`cpu_core`) L1d load miss rate on hybrid CPUs, or matched-PMU L1d miss rate
    /// on non-hybrid CPUs, avoiding denominator distortion from tiers that do not support
    /// `L1-dcache-load-misses`.
    pub l1d_miss_rate_core: Option<f64>,
    /// Matched-PMU cache miss rate (`cache_misses / cache_references`).
    pub cache_miss_rate: Option<f64>,
    /// Matched-PMU branch misprediction rate (`branch_misses / branch_instructions`).
    pub branch_miss_rate: Option<f64>,
}

/// Structured summary parsed from `perf stat -x, --no-scale` CSV output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerfStatSummary {
    /// CPU affinity list passed via `taskset -c`, if pinned.
    pub pin_cpus: Option<String>,
    /// Whether `--no-scale` was passed to `perf stat`.
    pub no_scale: bool,
    /// Per-PMU breakdown (e.g. `cpu_core`, `cpu_atom`, `cpu_lowpower`, or `default`).
    pub per_pmu: BTreeMap<String, PerfEventCounts>,
    /// Summed counts across all PMU tiers that counted each event.
    pub totals: PerfEventCounts,
    /// Derived ratios guarded against hybrid unsupported-event denominator skew.
    pub derived: PerfDerivedMetrics,
    /// Raw event identifiers reported as `<not counted>`.
    pub not_counted_events: Vec<String>,
    /// Raw event identifiers reported as `<not supported>`.
    pub not_supported_events: Vec<String>,
}

/// Options controlling monitored subprocess execution.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CommandRunOptions {
    /// Optional CPU list passed to `taskset -c <LIST>` outside `perf stat`.
    pub pin_cpus: Option<String>,
    /// Whether to wrap execution in `perf stat -x, --no-scale`.
    pub perf_stat: bool,
    /// Whether to wrap the inner target command with `/usr/bin/time -f %M -o <file>`.
    pub measure_rss_via_time: bool,
    /// Optional directory for temporary `perf` / `time` output files (defaults to `temp_dir`).
    pub scratch_dir: Option<PathBuf>,
}

/// Fully constructed external command line plan ready for execution or unit inspection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommandPlan {
    /// Executable invoked at the outermost wrapper layer (`taskset`, `perf`, `/usr/bin/time`, or target).
    pub program: OsString,
    /// Ordered argument list passed to `program`.
    pub args: Vec<OsString>,
    /// File path receiving `perf stat -x, --no-scale -o <path>` output, if enabled.
    pub perf_csv_path: Option<PathBuf>,
    /// File path receiving `/usr/bin/time -f %M -o <path>` peak RSS in KiB, if enabled.
    pub rss_file_path: Option<PathBuf>,
}

/// Captured timing, status, output, RSS, and optional hardware counters from a child process.
#[derive(Clone, Debug)]
pub struct CommandOutcome {
    /// Child process exit status.
    pub status: ExitStatus,
    /// Captured UTF-8 stdout (lossily decoded).
    pub stdout: String,
    /// Captured UTF-8 stderr (lossily decoded).
    pub stderr: String,
    /// Monotonic wall-clock duration in milliseconds.
    pub wall_ms: f64,
    /// Peak resident set size in KiB measured via `/usr/bin/time`, if enabled and available.
    pub peak_rss_kb: Option<u64>,
    /// Parsed hardware performance counter summary, if `perf stat` ran.
    pub perf: Option<PerfStatSummary>,
}

/// Validates a Linux CPU list string (e.g. `"0"`, `"0-5"`, `"0-13"`, `"0-5,14-15"`).
pub fn validate_cpu_list(spec: &str) -> Result<()> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(ArborError::InvalidConfig {
            field: "pin_cpus",
            reason: "CPU list must not be empty".to_string(),
        });
    }

    for part in trimmed.split(',') {
        if part.is_empty() {
            return Err(ArborError::InvalidConfig {
                field: "pin_cpus",
                reason: format!("empty segment in CPU list '{spec}'"),
            });
        }
        if let Some((start_str, end_str)) = part.split_once('-') {
            let start: u32 = start_str.parse().map_err(|_| ArborError::InvalidConfig {
                field: "pin_cpus",
                reason: format!("invalid CPU range start '{start_str}' in '{spec}'"),
            })?;
            let end: u32 = end_str.parse().map_err(|_| ArborError::InvalidConfig {
                field: "pin_cpus",
                reason: format!("invalid CPU range end '{end_str}' in '{spec}'"),
            })?;
            if start > end {
                return Err(ArborError::InvalidConfig {
                    field: "pin_cpus",
                    reason: format!("CPU range start ({start}) > end ({end}) in '{spec}'"),
                });
            }
        } else {
            let _: u32 = part.parse().map_err(|_| ArborError::InvalidConfig {
                field: "pin_cpus",
                reason: format!("invalid CPU id '{part}' in '{spec}'"),
            })?;
        }
    }

    Ok(())
}

/// Reads `/proc/sys/kernel/perf_event_paranoid` if present.
pub fn read_perf_event_paranoid() -> Option<i32> {
    let text = std::fs::read_to_string("/proc/sys/kernel/perf_event_paranoid").ok()?;
    text.trim().parse::<i32>().ok()
}

/// Detects hybrid PMU devices exposed under `/sys/bus/event_source/devices/`.
pub fn detect_hybrid_pmus() -> Vec<String> {
    HYBRID_PMU_NAMES
        .iter()
        .filter(|name| {
            Path::new("/sys/bus/event_source/devices")
                .join(name)
                .exists()
        })
        .map(|name| (*name).to_string())
        .collect()
}

/// Classifies `perf stat -x, --no-scale -e cycles` probe output into [`PerfAvailability`].
///
/// Requires at least one actually counted `cycles` value (`totals.cycles.is_some()`) before
/// reporting [`PerfAvailability::Available`], preventing false positives in containers or VMs
/// where `perf stat` exits 0 with `<not supported>` / `<not counted>` rows.
pub fn classify_perf_probe_output(
    success: bool,
    exit_desc: &str,
    stderr: &str,
    paranoid_level: Option<i32>,
    hybrid_pmus: Vec<String>,
) -> PerfAvailability {
    let lower = stderr.to_ascii_lowercase();
    let permission_blocked = lower.contains("perf_event_paranoid")
        || lower.contains("access to performance monitoring")
        || lower.contains("permission denied")
        || lower.contains("not allowed");

    if !success {
        if permission_blocked || paranoid_level.is_some_and(|lvl| lvl > 1) {
            if let Some(level) = paranoid_level {
                return PerfAvailability::BlockedByParanoid { level };
            }
        }
        return PerfAvailability::Unavailable {
            reason: format!(
                "perf probe exited with {exit_desc}: {}",
                stderr.lines().next().unwrap_or("unknown error").trim()
            ),
        };
    }

    if permission_blocked {
        if let Some(level) = paranoid_level {
            return PerfAvailability::BlockedByParanoid { level };
        }
    }

    match parse_perf_stat_csv(stderr, None, true) {
        Ok(summary) if summary.totals.cycles.is_some() => PerfAvailability::Available {
            paranoid_level,
            hybrid_pmus,
        },
        Ok(summary) => {
            let detail = if !summary.not_supported_events.is_empty() {
                "cycles counter reported as <not supported>"
            } else if !summary.not_counted_events.is_empty() {
                "cycles counter reported as <not counted> across all PMUs"
            } else {
                "perf probe produced no counted cycles rows"
            };
            PerfAvailability::Unavailable {
                reason: detail.to_string(),
            }
        }
        Err(err) => PerfAvailability::Unavailable {
            reason: format!("perf probe output could not be parsed: {err}"),
        },
    }
}

/// Probes whether `perf stat -x, --no-scale` is usable in the current environment.
pub fn probe_perf_availability() -> PerfAvailability {
    let paranoid_level = read_perf_event_paranoid();
    let hybrid_pmus = detect_hybrid_pmus();

    let probe_target = if Path::new("/bin/true").exists() {
        "/bin/true"
    } else {
        "true"
    };

    let output = match Command::new("perf")
        .env("LC_NUMERIC", "C")
        .args([
            "stat",
            "-x,",
            "--no-scale",
            "-e",
            "cycles",
            "--",
            probe_target,
        ])
        .output()
    {
        Ok(out) => out,
        Err(err) => {
            return PerfAvailability::Unavailable {
                reason: format!("failed to invoke 'perf': {err}"),
            };
        }
    };

    let stderr = String::from_utf8_lossy(&output.stderr);
    let exit_desc = output.status.to_string();
    classify_perf_probe_output(
        output.status.success(),
        &exit_desc,
        &stderr,
        paranoid_level,
        hybrid_pmus,
    )
}

/// Reads the current process's peak RSS (`VmHWM`) in KiB from `/proc/self/status`.
pub fn read_self_peak_rss_kb() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    parse_vm_hwm_kb(&status)
}

/// Parses `VmHWM:` in KiB from a `/proc/<pid>/status` snapshot.
pub fn parse_vm_hwm_kb(status_text: &str) -> Option<u64> {
    for line in status_text.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let token = rest.split_whitespace().next()?;
            return token.parse::<u64>().ok();
        }
    }
    None
}

/// Builds the exact command line wrapping `taskset` (outermost), `perf stat -x, --no-scale`,
/// optional `/usr/bin/time`, and the target binary without spawning a process.
pub fn build_command_plan(
    program: &Path,
    args: &[String],
    opts: &CommandRunOptions,
) -> Result<CommandPlan> {
    if let Some(cpulist) = &opts.pin_cpus {
        validate_cpu_list(cpulist)?;
    }

    let base_dir = opts.scratch_dir.clone().unwrap_or_else(std::env::temp_dir);
    let pid = std::process::id();
    let nonce = SCRATCH_NONCE.fetch_add(1, Ordering::Relaxed);

    let perf_csv_path = opts
        .perf_stat
        .then(|| base_dir.join(format!("arborsum_perf_{pid}_{nonce}.csv")));

    let use_gnu_time = opts.measure_rss_via_time && Path::new(GNU_TIME_BIN).is_file();
    let rss_file_path =
        use_gnu_time.then(|| base_dir.join(format!("arborsum_rss_{pid}_{nonce}.txt")));

    let mut tokens: Vec<OsString> = Vec::with_capacity(args.len() + 20);

    // Rule 1: `taskset -c <CPULIST>` MUST always sit OUTSIDE `perf stat`.
    if let Some(cpulist) = &opts.pin_cpus {
        tokens.push(OsString::from("taskset"));
        tokens.push(OsString::from("-c"));
        tokens.push(OsString::from(cpulist.trim()));
    }

    // Rule 2: `perf stat -x, --no-scale` MUST always pass `--no-scale`.
    if let Some(perf_path) = &perf_csv_path {
        tokens.push(OsString::from("perf"));
        tokens.push(OsString::from("stat"));
        tokens.push(OsString::from("-x,"));
        tokens.push(OsString::from("--no-scale"));
        tokens.push(OsString::from("-e"));
        tokens.push(OsString::from(DEFAULT_PERF_EVENTS.join(",")));
        tokens.push(OsString::from("-o"));
        tokens.push(perf_path.as_os_str().to_os_string());
        tokens.push(OsString::from("--"));
    }

    if let Some(rss_path) = &rss_file_path {
        tokens.push(OsString::from(GNU_TIME_BIN));
        tokens.push(OsString::from("-f"));
        tokens.push(OsString::from("%M"));
        tokens.push(OsString::from("-o"));
        tokens.push(rss_path.as_os_str().to_os_string());
    }

    tokens.push(program.as_os_str().to_os_string());
    for arg in args {
        tokens.push(OsString::from(arg));
    }

    let mut iter = tokens.into_iter();
    let outer_program = iter.next().ok_or_else(|| ArborError::InvalidConfig {
        field: "program",
        reason: "empty command plan".to_string(),
    })?;
    let outer_args: Vec<OsString> = iter.collect();

    Ok(CommandPlan {
        program: outer_program,
        args: outer_args,
        perf_csv_path,
        rss_file_path,
    })
}

/// Runs `program` with wall-clock timing, optional CPU pinning, optional `perf stat`, and
/// optional `/usr/bin/time` peak RSS capture.
pub fn run_monitored_command(
    program: &Path,
    args: &[String],
    opts: &CommandRunOptions,
) -> Result<CommandOutcome> {
    let plan = build_command_plan(program, args, opts)?;

    let mut cmd = Command::new(&plan.program);
    cmd.args(&plan.args);
    if opts.perf_stat || opts.measure_rss_via_time {
        cmd.env("LC_NUMERIC", "C");
    }

    let t0 = Instant::now();
    let output_res = cmd.output();
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let output = match output_res {
        Ok(out) => out,
        Err(err) => {
            cleanup_optional_file(plan.perf_csv_path.as_deref());
            cleanup_optional_file(plan.rss_file_path.as_deref());
            return Err(ArborError::Io {
                context: "run_monitored_command",
                message: format!(
                    "failed to spawn '{}': {err}",
                    Path::new(&plan.program).display()
                ),
            });
        }
    };

    let peak_rss_kb = if let Some(rss_path) = &plan.rss_file_path {
        let parsed = std::fs::read_to_string(rss_path)
            .ok()
            .and_then(|s| parse_gnu_time_rss_kb(&s));
        cleanup_optional_file(Some(rss_path.as_path()));
        parsed
    } else {
        None
    };

    let perf = if let Some(perf_path) = &plan.perf_csv_path {
        let perf_res = if output.status.success() {
            std::fs::read_to_string(perf_path)
                .map_err(|err| ArborError::Io {
                    context: "run_monitored_command::perf_csv",
                    message: format!("failed to read '{}': {err}", perf_path.display()),
                })
                .and_then(|csv| parse_perf_stat_csv(&csv, opts.pin_cpus.clone(), true))
                .map(Some)
        } else {
            Ok(None)
        };
        cleanup_optional_file(Some(perf_path.as_path()));
        perf_res?
    } else {
        None
    };

    Ok(CommandOutcome {
        status: output.status,
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        wall_ms,
        peak_rss_kb,
        perf,
    })
}

/// Parses 7-column `perf stat -x, --no-scale` CSV output across hybrid (`cpu_core/`,
/// `cpu_atom/`, `cpu_lowpower/`) and non-hybrid unprefixed event rows.
///
/// Treats `<not counted>` and `<not supported>` cleanly as `None`, preserves both per-PMU
/// breakdowns and summed totals, and computes hybrid-safe derived ratios.
pub fn parse_perf_stat_csv(
    csv: &str,
    pin_cpus: Option<String>,
    no_scale: bool,
) -> Result<PerfStatSummary> {
    let mut per_pmu: BTreeMap<String, PerfEventCounts> = BTreeMap::new();
    let mut not_counted_events = Vec::new();
    let mut not_supported_events = Vec::new();

    for (line_idx, raw_line) in csv.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() < 3 {
            return Err(ArborError::InvalidData {
                context: "parse_perf_stat_csv",
                reason: format!(
                    "line {}: expected at least 3 CSV columns, got {} ('{line}')",
                    line_idx + 1,
                    cols.len()
                ),
            });
        }

        let val_tok = cols[0].trim();
        let event_raw = cols[2].trim();
        let time_running_ns = cols
            .get(3)
            .and_then(|s| s.trim().parse::<u64>().ok())
            .filter(|&ns| ns > 0);
        let pct_enabled = cols.get(4).and_then(|s| s.trim().parse::<f64>().ok());

        let (pmu_key, canonical_event) = split_pmu_and_event(event_raw);
        let entry = per_pmu.entry(pmu_key).or_default();

        if val_tok.eq_ignore_ascii_case("<not counted>") {
            not_counted_events.push(event_raw.to_string());
            continue;
        }
        if val_tok.eq_ignore_ascii_case("<not supported>") {
            not_supported_events.push(event_raw.to_string());
            continue;
        }

        let count = parse_counter_value(val_tok, line_idx + 1)?;
        accumulate_event_slot(entry, &canonical_event, count);

        if let Some(ns) = time_running_ns {
            entry.time_running_ns = Some(entry.time_running_ns.map_or(ns, |cur| cur.max(ns)));
        }
        if let Some(pct) = pct_enabled
            && pct.is_finite()
        {
            entry.min_pct_enabled = Some(entry.min_pct_enabled.map_or(pct, |cur| cur.min(pct)));
        }
    }

    let mut totals = PerfEventCounts::default();
    for pmu_counts in per_pmu.values_mut() {
        pmu_counts.recompute_ratios();
        add_opt(&mut totals.cycles, pmu_counts.cycles);
        add_opt(&mut totals.instructions, pmu_counts.instructions);
        add_opt(&mut totals.cache_references, pmu_counts.cache_references);
        add_opt(&mut totals.cache_misses, pmu_counts.cache_misses);
        add_opt(&mut totals.l1d_loads, pmu_counts.l1d_loads);
        add_opt(&mut totals.l1d_load_misses, pmu_counts.l1d_load_misses);
        add_opt(
            &mut totals.branch_instructions,
            pmu_counts.branch_instructions,
        );
        add_opt(&mut totals.branch_misses, pmu_counts.branch_misses);
        if let Some(ns) = pmu_counts.time_running_ns {
            totals.time_running_ns = Some(totals.time_running_ns.map_or(ns, |cur| cur.max(ns)));
        }
        if let Some(pct) = pmu_counts.min_pct_enabled {
            totals.min_pct_enabled = Some(totals.min_pct_enabled.map_or(pct, |cur| cur.min(pct)));
        }
    }
    totals.recompute_ratios();

    // Compute hybrid-safe derived ratios:
    // - `l1d_miss_rate_core` uses `cpu_core` directly when present, or sums only PMU tiers
    //   where BOTH `l1d_loads` and `l1d_load_misses` were counted.
    let l1d_miss_rate_core = if let Some(core) = per_pmu.get("cpu_core") {
        core.l1d_miss_rate
    } else {
        matched_pmu_ratio(&per_pmu, |c| (c.l1d_load_misses, c.l1d_loads))
    };

    let derived = PerfDerivedMetrics {
        ipc: matched_pmu_ratio(&per_pmu, |c| (c.instructions, c.cycles)),
        l1d_miss_rate_core,
        cache_miss_rate: matched_pmu_ratio(&per_pmu, |c| (c.cache_misses, c.cache_references)),
        branch_miss_rate: matched_pmu_ratio(&per_pmu, |c| (c.branch_misses, c.branch_instructions)),
    };

    Ok(PerfStatSummary {
        pin_cpus,
        no_scale,
        per_pmu,
        totals,
        derived,
        not_counted_events,
        not_supported_events,
    })
}

fn split_pmu_and_event(raw: &str) -> (String, String) {
    let trimmed = raw.trim();
    if let Some((pmu, rest)) = trimmed.split_once('/') {
        let event_core = rest.split('/').next().unwrap_or(rest);
        let event_clean = event_core.split(':').next().unwrap_or(event_core).trim();
        (pmu.trim().to_string(), event_clean.to_string())
    } else {
        let event_clean = trimmed.split(':').next().unwrap_or(trimmed).trim();
        ("default".to_string(), event_clean.to_string())
    }
}

fn parse_counter_value(tok: &str, line_no: usize) -> Result<u64> {
    if let Ok(v) = tok.parse::<u64>() {
        return Ok(v);
    }
    let f: f64 = tok.parse().map_err(|_| ArborError::InvalidData {
        context: "parse_perf_stat_csv",
        reason: format!("line {line_no}: invalid counter value '{tok}'"),
    })?;
    if !f.is_finite() || f < 0.0 {
        return Err(ArborError::InvalidData {
            context: "parse_perf_stat_csv",
            reason: format!("line {line_no}: negative or non-finite counter value '{tok}'"),
        });
    }
    Ok(f.round() as u64)
}

fn accumulate_event_slot(counts: &mut PerfEventCounts, event: &str, val: u64) {
    match event {
        "cycles" | "cpu-cycles" => add_opt(&mut counts.cycles, Some(val)),
        "instructions" => add_opt(&mut counts.instructions, Some(val)),
        "cache-references" => add_opt(&mut counts.cache_references, Some(val)),
        "cache-misses" => add_opt(&mut counts.cache_misses, Some(val)),
        "L1-dcache-loads" => add_opt(&mut counts.l1d_loads, Some(val)),
        "L1-dcache-load-misses" => add_opt(&mut counts.l1d_load_misses, Some(val)),
        "branch-instructions" | "branches" => add_opt(&mut counts.branch_instructions, Some(val)),
        "branch-misses" => add_opt(&mut counts.branch_misses, Some(val)),
        _ => {}
    }
}

fn add_opt(dst: &mut Option<u64>, src: Option<u64>) {
    if let Some(v) = src {
        *dst = Some(dst.map_or(v, |cur| cur.saturating_add(v)));
    }
}

fn ratio(num: Option<u64>, den: Option<u64>) -> Option<f64> {
    let n = num?;
    let d = den?;
    if d == 0 {
        None
    } else {
        Some(n as f64 / d as f64)
    }
}

fn matched_pmu_ratio<F>(per_pmu: &BTreeMap<String, PerfEventCounts>, extract: F) -> Option<f64>
where
    F: Fn(&PerfEventCounts) -> (Option<u64>, Option<u64>),
{
    let mut sum_num: u64 = 0;
    let mut sum_den: u64 = 0;
    let mut matched = false;

    for counts in per_pmu.values() {
        if let (Some(n), Some(d)) = extract(counts) {
            sum_num = sum_num.saturating_add(n);
            sum_den = sum_den.saturating_add(d);
            matched = true;
        }
    }

    if matched && sum_den > 0 {
        Some(sum_num as f64 / sum_den as f64)
    } else {
        None
    }
}

fn parse_gnu_time_rss_kb(text: &str) -> Option<u64> {
    text.lines()
        .rev()
        .find_map(|line| line.trim().parse::<u64>().ok())
}

fn cleanup_optional_file(path: Option<&Path>) {
    if let Some(p) = path {
        let _ = std::fs::remove_file(p);
    }
}
