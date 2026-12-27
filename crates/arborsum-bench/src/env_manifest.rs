//! Reproducible runtime hardware, toolchain, and Git provenance manifest for `arborsum-bench`.
//!
//! Captured purely at runtime (zero `build.rs`, zero external crate dependencies,
//! `#![forbid(unsafe_code)]`) so `arborsum-bench` never triggers unnecessary incremental rebuilds
//! on Git changes while still recording exact commit/dirty state, hardware topology, memory,
//! OS kernel, CPU governor, SIMD capability, and UTC timestamp in every JSON and Markdown report.
//!
//! **OSS hygiene invariant:** Never records hostnames, usernames, or machine-local absolute paths.

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use arborsum_core::CpuTopology;
use serde::{Deserialize, Serialize};

/// Serializable provenance and hardware snapshot embedded in every `arborsum-bench` report.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunEnvironment {
    /// UTC ISO-8601 timestamp (`YYYY-MM-DDTHH:MM:SSZ`) when the report was generated.
    pub recorded_at_utc: String,
    /// Full 40-character Git commit SHA of `HEAD`, when invoked inside a Git checkout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_commit: Option<String>,
    /// Abbreviated Git commit SHA (7+ hex chars), when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_commit_short: Option<String>,
    /// Current Git branch name (or `"HEAD"` when detached), when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_branch: Option<String>,
    /// Whether tracked repository files had uncommitted modifications when the benchmark ran.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_dirty: Option<bool>,
    /// Output of `rustc --version` on `PATH`, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rustc_version: Option<String>,
    /// Target CPU architecture (`std::env::consts::ARCH`).
    pub target_arch: String,
    /// Target operating system (`std::env::consts::OS`).
    pub target_os: String,
    /// Build optimization profile (`"release"` or `"debug"`).
    pub build_profile: String,
    /// Compile-time target SIMD features baked into the `arborsum-bench` binary.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub compiled_simd: Vec<String>,
    /// Runtime-detected CPU SIMD features on the executing host.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub runtime_simd: Vec<String>,
    /// Host CPU marketing/model string (e.g. from Linux `/proc/cpuinfo`), when readable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_model: Option<String>,
    /// Total installed physical RAM in MiB (e.g. from Linux `/proc/meminfo`), when readable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_memory_mib: Option<u64>,
    /// Operating system name and kernel release (e.g. `"Linux 6.x.y"`), when readable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub os_kernel: Option<String>,
    /// Active CPU frequency scaling governor on the first allowed CPU, when readable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_governor: Option<String>,
    /// Whether Simultaneous Multithreading (SMT / Hyper-Threading) is active, when readable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smt_active: Option<bool>,
    /// Total online logical CPUs visible to the host OS.
    pub online_cpus: usize,
    /// Allowed logical CPU mask formatted as compact ranges (e.g. `"0-15"` or `"0-5"`).
    pub allowed_cpus: String,
    /// Number of allowed logical CPUs attached to a shared L3 cache ring.
    pub l3_coherent_cpus: usize,
}

impl RunEnvironment {
    /// Captures the current runtime hardware, toolchain, and Git provenance snapshot.
    #[must_use]
    pub fn detect(topology: &CpuTopology) -> Self {
        let unix_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let recorded_at_utc = format_unix_timestamp_utc(unix_secs);

        let (git_commit, git_commit_short, git_branch, git_dirty) = probe_git_provenance();
        let rustc_version = run_command_stdout("rustc", &["--version"], None);
        let first_allowed_cpu = topology.allowed_cpus().first().copied().unwrap_or(0);

        Self {
            recorded_at_utc,
            git_commit,
            git_commit_short,
            git_branch,
            git_dirty,
            rustc_version,
            target_arch: std::env::consts::ARCH.to_string(),
            target_os: std::env::consts::OS.to_string(),
            build_profile: if cfg!(debug_assertions) {
                "debug".to_string()
            } else {
                "release".to_string()
            },
            compiled_simd: detect_compiled_simd(),
            runtime_simd: detect_runtime_simd(),
            cpu_model: detect_cpu_model(),
            total_memory_mib: detect_total_memory_mib(),
            os_kernel: detect_os_kernel(),
            cpu_governor: detect_cpu_governor(first_allowed_cpu),
            smt_active: detect_smt_active(),
            online_cpus: topology.online_cpus().len(),
            allowed_cpus: format_cpu_list(topology.allowed_cpus()),
            l3_coherent_cpus: topology.l3_coherent_cpus().len(),
        }
    }

    /// Captures the current runtime environment by detecting host [`CpuTopology`] first.
    #[must_use]
    pub fn detect_default() -> Self {
        let topology = CpuTopology::detect();
        Self::detect(&topology)
    }
}

/// Formats a list of CPU IDs into compact Linux-style ranges (e.g. `[0,1,2,4,5]` -> `"0-2,4-5"`).
#[must_use]
pub fn format_cpu_list(cpus: &[u32]) -> String {
    if cpus.is_empty() {
        return "none".to_string();
    }
    let mut sorted = cpus.to_vec();
    sorted.sort_unstable();
    sorted.dedup();

    let mut out = String::new();
    let mut start = sorted[0];
    let mut prev = sorted[0];
    for &id in &sorted[1..] {
        if id == prev.saturating_add(1) {
            prev = id;
        } else {
            append_cpu_range(&mut out, start, prev);
            start = id;
            prev = id;
        }
    }
    append_cpu_range(&mut out, start, prev);
    out
}

fn append_cpu_range(out: &mut String, start: u32, end: u32) {
    if !out.is_empty() {
        out.push(',');
    }
    if start == end {
        let _ = write!(out, "{start}");
    } else {
        let _ = write!(out, "{start}-{end}");
    }
}

/// Formats a Unix epoch timestamp (seconds) as UTC ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`).
#[must_use]
pub fn format_unix_timestamp_utc(unix_secs: u64) -> String {
    let days = (unix_secs / 86_400) as i64;
    let sod = unix_secs % 86_400;
    let hour = sod / 3_600;
    let minute = (sod % 3_600) / 60;
    let second = sod % 60;
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Howard Hinnant's proleptic Gregorian civil-from-days algorithm (`1970-01-01` -> day `0`).
const fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m as u32, d as u32)
}

/// Renders compact Git/toolchain/hardware provenance bullets into a Markdown report header.
pub fn append_environment_markdown(out: &mut String, env: &RunEnvironment) {
    let mut build_parts: Vec<String> = Vec::new();
    if let Some(short) = env
        .git_commit_short
        .as_deref()
        .or(env.git_commit.as_deref())
    {
        let dirty_tag = match env.git_dirty {
            Some(true) => "dirty",
            Some(false) => "clean",
            None => "unknown",
        };
        let branch_suffix = match env.git_branch.as_deref() {
            Some(b) if !b.is_empty() && b != "HEAD" => format!(", `{b}`"),
            _ => String::new(),
        };
        build_parts.push(format!("git `{short}` ({dirty_tag}{branch_suffix})"));
    }
    if !env.build_profile.is_empty() || !env.target_arch.is_empty() {
        build_parts.push(format!(
            "`{}` (`{}-{}`)",
            env.build_profile, env.target_arch, env.target_os
        ));
    }
    if let Some(rustc) = env.rustc_version.as_deref() {
        build_parts.push(format!("`{rustc}`"));
    }
    if !env.runtime_simd.is_empty() {
        build_parts.push(format!("SIMD runtime=`[{}]`", env.runtime_simd.join(", ")));
    }
    if !env.compiled_simd.is_empty() {
        build_parts.push(format!("compiled=`[{}]`", env.compiled_simd.join(", ")));
    }
    if !build_parts.is_empty() {
        let _ = writeln!(out, "- **Build:** {}", build_parts.join(" · "));
    }

    let mut hw_parts: Vec<String> = Vec::new();
    if let Some(model) = env.cpu_model.as_deref() {
        hw_parts.push(format!("`{model}`"));
    }
    if env.online_cpus > 0 {
        hw_parts.push(format!(
            "`{}` online / `{}` L3-coherent CPUs (allowed `{}`)",
            env.online_cpus, env.l3_coherent_cpus, env.allowed_cpus
        ));
    }
    if let Some(mib) = env.total_memory_mib {
        let gib = (mib as f64) / 1024.0;
        hw_parts.push(format!("`{gib:.1} GiB` RAM"));
    }
    if let Some(kernel) = env.os_kernel.as_deref() {
        hw_parts.push(format!("`{kernel}`"));
    }
    if let Some(gov) = env.cpu_governor.as_deref() {
        hw_parts.push(format!("governor=`{gov}`"));
    }
    if let Some(smt) = env.smt_active {
        hw_parts.push(format!("smt=`{}`", if smt { "on" } else { "off" }));
    }
    if !hw_parts.is_empty() {
        let _ = writeln!(out, "- **Hardware:** {}", hw_parts.join(" · "));
    }

    if !env.recorded_at_utc.is_empty() {
        let _ = writeln!(out, "- **Recorded:** `{}`", env.recorded_at_utc);
    }
}

fn run_command_stdout(program: &str, args: &[&str], dir: Option<&Path>) -> Option<String> {
    let mut cmd = Command::new(program);
    if let Some(cwd) = dir {
        cmd.current_dir(cwd);
    }
    cmd.args(args);
    let output = cmd.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn probe_git_provenance() -> (Option<String>, Option<String>, Option<String>, Option<bool>) {
    // Prefer current working directory; fall back to crate manifest directory when invoked
    // from an out-of-tree working directory (paths are never serialized into the report).
    let repo_dir: Option<&Path> =
        if run_command_stdout("git", &["rev-parse", "HEAD"], None).is_some() {
            None
        } else {
            let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
            if run_command_stdout("git", &["rev-parse", "HEAD"], Some(manifest_dir)).is_some() {
                Some(manifest_dir)
            } else {
                return (None, None, None, None);
            }
        };

    let full = run_command_stdout("git", &["rev-parse", "HEAD"], repo_dir);
    let short = run_command_stdout("git", &["rev-parse", "--short=7", "HEAD"], repo_dir);
    let branch = run_command_stdout("git", &["rev-parse", "--abbrev-ref", "HEAD"], repo_dir);
    let dirty = Command::new("git")
        .args(["status", "--porcelain", "--untracked-files=no"])
        .current_dir(repo_dir.unwrap_or_else(|| Path::new(".")))
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| !out.stdout.iter().all(u8::is_ascii_whitespace));

    (full, short, branch, dirty)
}

fn detect_compiled_simd() -> Vec<String> {
    let mut features = Vec::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if cfg!(target_feature = "sse4.2") {
            features.push("sse4.2".to_string());
        }
        if cfg!(target_feature = "avx2") {
            features.push("avx2".to_string());
        }
        if cfg!(target_feature = "fma") {
            features.push("fma".to_string());
        }
        if cfg!(target_feature = "avx512f") {
            features.push("avx512f".to_string());
        }
        if cfg!(target_feature = "avx512dq") {
            features.push("avx512dq".to_string());
        }
        if cfg!(target_feature = "avx512vl") {
            features.push("avx512vl".to_string());
        }
        if cfg!(target_feature = "avx512bw") {
            features.push("avx512bw".to_string());
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if cfg!(target_feature = "neon") {
            features.push("neon".to_string());
        }
    }
    features
}

fn detect_runtime_simd() -> Vec<String> {
    let mut features = Vec::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::arch::is_x86_feature_detected!("sse4.2") {
            features.push("sse4.2".to_string());
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            features.push("avx2".to_string());
        }
        if std::arch::is_x86_feature_detected!("fma") {
            features.push("fma".to_string());
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            features.push("avx512f".to_string());
        }
        if std::arch::is_x86_feature_detected!("avx512dq") {
            features.push("avx512dq".to_string());
        }
        if std::arch::is_x86_feature_detected!("avx512vl") {
            features.push("avx512vl".to_string());
        }
        if std::arch::is_x86_feature_detected!("avx512bw") {
            features.push("avx512bw".to_string());
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            features.push("neon".to_string());
        }
    }
    features
}

fn detect_cpu_model() -> Option<String> {
    if let Ok(content) = fs::read_to_string("/proc/cpuinfo")
        && let Some(model) = parse_proc_cpuinfo_model(&content)
    {
        return Some(model);
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(brand) = run_command_stdout("sysctl", &["-n", "machdep.cpu.brand_string"], None)
        {
            return Some(brand);
        }
    }
    None
}

/// Extracts the first human-readable CPU model string from Linux `/proc/cpuinfo` text.
#[must_use]
pub fn parse_proc_cpuinfo_model(content: &str) -> Option<String> {
    for key in ["model name", "Hardware", "Processor", "cpu model"] {
        for line in content.lines() {
            let Some((lhs, rhs)) = line.split_once(':') else {
                continue;
            };
            if lhs.trim() == key {
                let value = rhs.trim();
                if !value.is_empty() {
                    return Some(value.to_string());
                }
            }
        }
    }
    None
}

fn detect_total_memory_mib() -> Option<u64> {
    let content = fs::read_to_string("/proc/meminfo").ok()?;
    parse_proc_meminfo_total_mib(&content)
}

/// Extracts total physical RAM in MiB from Linux `/proc/meminfo` text.
#[must_use]
pub fn parse_proc_meminfo_total_mib(content: &str) -> Option<u64> {
    for line in content.lines() {
        let Some(rest) = line.strip_prefix("MemTotal:") else {
            continue;
        };
        let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
        return Some(kib / 1024);
    }
    None
}

fn detect_os_kernel() -> Option<String> {
    if let (Ok(ostype), Ok(release)) = (
        fs::read_to_string("/proc/sys/kernel/ostype"),
        fs::read_to_string("/proc/sys/kernel/osrelease"),
    ) {
        let os = ostype.trim();
        let rel = release.trim();
        if !os.is_empty() && !rel.is_empty() {
            return Some(format!("{os} {rel}"));
        }
    }
    run_command_stdout("uname", &["-sr"], None)
}

fn detect_cpu_governor(cpu_id: u32) -> Option<String> {
    let path = format!("/sys/devices/system/cpu/cpu{cpu_id}/cpufreq/scaling_governor");
    let raw = fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn detect_smt_active() -> Option<bool> {
    let raw = fs::read_to_string("/sys/devices/system/cpu/smt/active").ok()?;
    match raw.trim() {
        "1" => Some(true),
        "0" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_timestamp_formatting_covers_epoch_leap_year_and_modern_dates() {
        assert_eq!(format_unix_timestamp_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(
            format_unix_timestamp_utc(1_709_164_800),
            "2024-02-29T00:00:00Z"
        );
        assert_eq!(
            format_unix_timestamp_utc(1_709_251_199),
            "2024-02-29T23:59:59Z"
        );
        assert_eq!(
            format_unix_timestamp_utc(1_766_300_574),
            "2025-12-21T07:02:54Z"
        );
    }

    #[test]
    fn cpu_list_formatting_compresses_ranges_and_deduplicates() {
        assert_eq!(format_cpu_list(&[]), "none");
        assert_eq!(format_cpu_list(&[3]), "3");
        assert_eq!(format_cpu_list(&[0, 1, 2, 3, 4, 5]), "0-5");
        assert_eq!(
            format_cpu_list(&[5, 0, 1, 4, 5, 7, 9, 10]),
            "0-1,4-5,7,9-10"
        );
    }

    #[test]
    fn proc_parsers_extract_cpu_model_and_memory_mib() {
        let cpuinfo = "\
processor\t: 0
vendor_id\t: GenuineIntel
model name\t: Intel(R) Core(TM) Ultra 7 155H
cpu MHz\t\t: 2500.000
";
        assert_eq!(
            parse_proc_cpuinfo_model(cpuinfo).as_deref(),
            Some("Intel(R) Core(TM) Ultra 7 155H")
        );

        let meminfo = "\
MemTotal:       32604160 kB
MemFree:         8123456 kB
";
        assert_eq!(parse_proc_meminfo_total_mib(meminfo), Some(31_840));
    }

    #[test]
    fn detected_environment_has_valid_git_hardware_and_zero_local_paths() {
        let env = RunEnvironment::detect_default();
        assert_eq!(env.recorded_at_utc.len(), 20);
        assert!(env.recorded_at_utc.ends_with('Z'));
        assert!(!env.target_arch.is_empty());
        assert!(!env.target_os.is_empty());
        assert!(env.online_cpus >= 1);

        if let Some(sha) = env.git_commit.as_deref() {
            assert_eq!(sha.len(), 40);
            assert!(sha.bytes().all(|b| b.is_ascii_hexdigit()));
        }

        let json = serde_json::to_string(&env).expect("serialize RunEnvironment");
        let parsed: RunEnvironment =
            serde_json::from_str(&json).expect("deserialize RunEnvironment");
        assert_eq!(parsed, env);

        let mut md = String::new();
        append_environment_markdown(&mut md, &env);
        assert!(md.contains("- **Build:**"));
        assert!(md.contains("- **Hardware:**"));
        assert!(md.contains("- **Recorded:**"));

        // OSS hygiene check: neither JSON nor Markdown leaks local paths.
        for text in [&json, &md] {
            assert!(!text.contains("/home/"), "leaked /home/ in {text}");
            assert!(!text.contains("/Users/"), "leaked /Users/ in {text}");
            assert!(!text.contains("C:\\"), "leaked Windows path in {text}");
        }

        // SIMD feature invariants: deduplicated, non-empty names, and AVX-512 sub-extensions imply avx512f.
        for list in [&env.runtime_simd, &env.compiled_simd] {
            let mut dedup = list.clone();
            dedup.sort();
            dedup.dedup();
            assert_eq!(dedup.len(), list.len());
            if list
                .iter()
                .any(|f| matches!(f.as_str(), "avx512dq" | "avx512vl" | "avx512bw"))
            {
                assert!(
                    list.iter().any(|f| f == "avx512f"),
                    "AVX-512 sub-extension reported without avx512f: {list:?}"
                );
            }
        }
    }
}
