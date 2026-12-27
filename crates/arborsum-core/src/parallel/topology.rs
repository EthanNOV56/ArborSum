//! Logical CPU and L3-cache coherence topology discovery.

#![deny(unsafe_code)]

use std::num::NonZeroUsize;

use crate::config::ParallelismConfig;
use crate::error::{ArborError, Result};
use crate::parallel::pool::MAX_POOL_THREADS;

/// Maximum span accepted in a single `<start>-<end>` CPU range token.
const MAX_CPU_RANGE_SPAN: u32 = 4096;

/// Maximum total logical CPU entries accumulated while parsing a CPU list.
const MAX_PARSED_CPUS: usize = 65_536;

/// Pure in-memory CPU descriptor used by [`CpuTopology::from_descriptors`] and unit tests.
#[cfg_attr(not(all(target_os = "linux", not(miri))), allow(dead_code))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RawCpuDescriptor {
    /// OS logical CPU identifier.
    pub cpu_id: u32,
    /// Whether this CPU exposes a Level-3 cache descriptor.
    pub has_l3_cache: bool,
    /// Optional OS-reported compute capacity (retained for diagnostics and future scheduling).
    #[allow(dead_code)]
    pub capacity: Option<u32>,
}

/// Discovered logical CPU and L3-cache coherence topology.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CpuTopology {
    /// All online logical CPU IDs reported by the OS (sorted, deduplicated).
    online_cpus: Vec<u32>,
    /// Subset of `online_cpus` permitted by the current process affinity mask.
    allowed_cpus: Vec<u32>,
    /// Subset of `allowed_cpus` attached to a shared Level-3 cache (or all `allowed_cpus`
    /// on platforms/architectures where no core exposes an L3 cache descriptor).
    l3_coherent_cpus: Vec<u32>,
    /// Subset of `allowed_cpus` that lack an L3 cache on a hybrid machine where at least
    /// one online CPU exposes an L3 cache (for example, off-ring low-power efficiency cores).
    off_ring_cpus: Vec<u32>,
    /// OS-reported available parallelism (`std::thread::available_parallelism()`, min 1),
    /// reflecting process affinity and Linux cgroup v1/v2 CPU quotas.
    available_parallelism: usize,
    /// Whether detailed Linux sysfs topology was successfully parsed.
    sysfs_detected: bool,
}

impl CpuTopology {
    /// Detects the active CPU and L3-cache coherence topology on the current host.
    ///
    /// On Linux, reads `/sys/devices/system/cpu/online`, per-CPU L3 cache descriptors, and
    /// `/proc/self/status` (`Cpus_allowed_list`). On non-Linux platforms, under Miri isolation,
    /// or if sysfs is unavailable, falls back cleanly to `std::thread::available_parallelism()`.
    pub fn detect() -> Self {
        let avail = std::thread::available_parallelism()
            .map(NonZeroUsize::get)
            .unwrap_or(1)
            .max(1);

        #[cfg(all(target_os = "linux", not(miri)))]
        {
            if let Some(topo) = detect_linux_sysfs(avail) {
                return topo;
            }
        }

        Self::fallback(avail)
    }

    /// Constructs a portable fallback topology when sysfs inspection is unavailable.
    fn fallback(available_parallelism: usize) -> Self {
        let avail = available_parallelism.max(1);
        let count = u32::try_from(avail).unwrap_or(u32::MAX);
        let online_cpus: Vec<u32> = (0..count).collect();
        let allowed_cpus = online_cpus.clone();
        let l3_coherent_cpus = online_cpus.clone();
        Self {
            online_cpus,
            allowed_cpus,
            l3_coherent_cpus,
            off_ring_cpus: Vec::new(),
            available_parallelism: avail,
            sysfs_detected: false,
        }
    }

    /// Builds a [`CpuTopology`] from in-memory CPU descriptors and an optional process affinity
    /// mask.
    #[cfg_attr(not(all(target_os = "linux", not(miri))), allow(dead_code))]
    pub(crate) fn from_descriptors(
        online: &[RawCpuDescriptor],
        allowed_mask: Option<&[u32]>,
        available_parallelism: usize,
    ) -> Self {
        let avail = available_parallelism.max(1);
        if online.is_empty() {
            return Self::fallback(avail);
        }

        let mut normalized: Vec<RawCpuDescriptor> = online.to_vec();
        normalized.sort_unstable_by_key(|d| d.cpu_id);
        let mut deduped: Vec<RawCpuDescriptor> = Vec::with_capacity(normalized.len());
        for desc in normalized {
            if let Some(last) = deduped.last_mut()
                && last.cpu_id == desc.cpu_id
            {
                last.has_l3_cache |= desc.has_l3_cache;
                last.capacity = last.capacity.max(desc.capacity);
            } else {
                deduped.push(desc);
            }
        }

        let online_cpus: Vec<u32> = deduped.iter().map(|d| d.cpu_id).collect();
        let any_machine_l3 = deduped.iter().any(|d| d.has_l3_cache);

        let allowed_descriptors: Vec<&RawCpuDescriptor> = match allowed_mask {
            Some(mask) => {
                let filtered: Vec<&RawCpuDescriptor> = deduped
                    .iter()
                    .filter(|d| mask.contains(&d.cpu_id))
                    .collect();
                if filtered.is_empty() {
                    deduped.iter().collect()
                } else {
                    filtered
                }
            }
            None => deduped.iter().collect(),
        };

        let allowed_cpus: Vec<u32> = allowed_descriptors.iter().map(|d| d.cpu_id).collect();

        let (l3_coherent_cpus, off_ring_cpus) = if any_machine_l3 {
            let mut l3 = Vec::with_capacity(allowed_descriptors.len());
            let mut off_ring = Vec::new();
            for desc in &allowed_descriptors {
                if desc.has_l3_cache {
                    l3.push(desc.cpu_id);
                } else {
                    off_ring.push(desc.cpu_id);
                }
            }
            (l3, off_ring)
        } else {
            (allowed_cpus.clone(), Vec::new())
        };

        Self {
            online_cpus,
            allowed_cpus,
            l3_coherent_cpus,
            off_ring_cpus,
            available_parallelism: avail,
            sysfs_detected: true,
        }
    }

    /// All online logical CPU IDs reported by the OS (sorted and deduplicated).
    #[inline]
    pub fn online_cpus(&self) -> &[u32] {
        &self.online_cpus
    }

    /// Subset of online CPUs permitted by the current process affinity mask.
    #[inline]
    pub fn allowed_cpus(&self) -> &[u32] {
        &self.allowed_cpus
    }

    /// Subset of allowed CPUs attached to a shared L3 cache (or all allowed CPUs when no core
    /// exposes an L3 cache descriptor).
    #[inline]
    pub fn l3_coherent_cpus(&self) -> &[u32] {
        &self.l3_coherent_cpus
    }

    /// Subset of allowed CPUs lacking an L3 cache on a hybrid system where other online CPUs
    /// expose an L3 cache.
    #[inline]
    pub fn off_ring_cpus(&self) -> &[u32] {
        &self.off_ring_cpus
    }

    /// OS-reported available parallelism (`>= 1`), honoring process affinity and cgroup quotas.
    #[inline]
    pub fn available_parallelism(&self) -> usize {
        self.available_parallelism
    }

    /// Returns `true` if the current allowed CPU set contains off-ring L3-less cores.
    #[inline]
    pub fn has_off_ring_cores(&self) -> bool {
        !self.off_ring_cpus.is_empty()
    }

    /// Returns `true` if detailed Linux sysfs CPU topology was parsed successfully.
    #[inline]
    pub fn is_sysfs_detected(&self) -> bool {
        self.sysfs_detected
    }

    /// Computes the default worker thread count for automatic parallelism (`num_threads == None`).
    ///
    /// Prefers L3-coherent cores to avoid stalling behind off-ring L3-less efficiency cores,
    /// falls back to `allowed_cpus` if the process is pinned exclusively to off-ring cores,
    /// and bounds the result by `available_parallelism` (cgroup CPU quotas) and `1..=MAX_POOL_THREADS`.
    #[inline]
    pub fn default_num_threads(&self) -> usize {
        let base = if !self.l3_coherent_cpus.is_empty() {
            self.l3_coherent_cpus.len()
        } else {
            self.allowed_cpus.len()
        };
        base.min(self.available_parallelism)
            .clamp(1, MAX_POOL_THREADS)
    }

    /// Resolves the effective thread count from a [`ParallelismConfig`].
    ///
    /// - Rejects `Some(0)` and `Some(n)` where `n > MAX_POOL_THREADS` with
    ///   [`ArborError::InvalidConfig`].
    /// - Returns explicit `Some(n)` verbatim without clamping.
    /// - Caps [`Self::default_num_threads`] by a positive `RAYON_NUM_THREADS`
    ///   for automatic sizing. Zero or an unset variable selects the topology default.
    pub fn resolve_num_threads(&self, config: &ParallelismConfig) -> Result<usize> {
        config.validate()?;
        match config.num_threads {
            Some(n) if n > MAX_POOL_THREADS => Err(ArborError::InvalidConfig {
                field: "num_threads",
                reason: format!("must be <= {MAX_POOL_THREADS}, got {n}"),
            }),
            Some(n) => Ok(n),
            None => {
                let default = self.default_num_threads();
                let Some(raw) = std::env::var_os("RAYON_NUM_THREADS") else {
                    return Ok(default);
                };
                let limit = raw
                    .to_str()
                    .and_then(|s| s.parse::<usize>().ok())
                    .ok_or_else(|| ArborError::InvalidConfig {
                        field: "RAYON_NUM_THREADS",
                        reason: "expected a non-negative integer thread count".to_owned(),
                    })?;
                Ok(if limit == 0 {
                    default
                } else {
                    default.min(limit)
                })
            }
        }
    }
}

/// Parses a Linux kernel CPU list string such as `"0-5,8,10-13\n"` into sorted, deduplicated
/// logical CPU IDs.
pub(crate) fn parse_cpu_list(raw: &str) -> Option<Vec<u32>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    let mut cpus = Vec::new();
    for token in trimmed.split(',') {
        if token.is_empty() {
            return None;
        }
        if let Some((start_str, end_str)) = token.split_once('-') {
            let start = parse_strict_u32(start_str)?;
            let end = parse_strict_u32(end_str)?;
            if start > end || (end - start) > MAX_CPU_RANGE_SPAN {
                return None;
            }
            let count = (end - start) as usize + 1;
            if cpus.len().saturating_add(count) > MAX_PARSED_CPUS {
                return None;
            }
            cpus.extend(start..=end);
        } else {
            let cpu = parse_strict_u32(token)?;
            if cpus.len() >= MAX_PARSED_CPUS {
                return None;
            }
            cpus.push(cpu);
        }
    }

    if cpus.is_empty() {
        return None;
    }
    cpus.sort_unstable();
    cpus.dedup();
    Some(cpus)
}

/// Parses an ASCII unsigned integer strictly (digits only; rejects empty strings and signs).
#[inline]
fn parse_strict_u32(s: &str) -> Option<u32> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse::<u32>().ok()
}

/// Parses the `Cpus_allowed_list:` entry from Linux `/proc/self/status` contents.
#[cfg_attr(not(all(target_os = "linux", not(miri))), allow(dead_code))]
pub(crate) fn parse_cpus_allowed_list(proc_status: &str) -> Option<Vec<u32>> {
    for line in proc_status.lines() {
        if let Some(rest) = line.strip_prefix("Cpus_allowed_list:") {
            return parse_cpu_list(rest);
        }
    }
    None
}

#[cfg(all(target_os = "linux", not(miri)))]
fn detect_linux_sysfs(available_parallelism: usize) -> Option<CpuTopology> {
    use std::fs;
    use std::io::ErrorKind;

    let online_raw = fs::read_to_string("/sys/devices/system/cpu/online").ok()?;
    let online_ids = parse_cpu_list(&online_raw)?;

    let mut descriptors = Vec::with_capacity(online_ids.len());
    for cpu_id in online_ids {
        let mut has_l3_cache = false;
        for index in 0..=5u32 {
            let level_path =
                format!("/sys/devices/system/cpu/cpu{cpu_id}/cache/index{index}/level");
            let Ok(level_raw) = fs::read_to_string(&level_path) else {
                continue;
            };
            if level_raw.trim() != "3" {
                continue;
            }
            let shared_path =
                format!("/sys/devices/system/cpu/cpu{cpu_id}/cache/index{index}/shared_cpu_list");
            let shared_valid = match fs::read_to_string(&shared_path) {
                Ok(shared_raw) => parse_cpu_list(&shared_raw).is_some(),
                Err(err) if err.kind() == ErrorKind::NotFound => true,
                Err(_) => false,
            };
            if shared_valid {
                has_l3_cache = true;
                break;
            }
        }

        let cap_path = format!("/sys/devices/system/cpu/cpu{cpu_id}/cpu_capacity");
        let capacity = fs::read_to_string(&cap_path)
            .ok()
            .and_then(|raw| parse_strict_u32(raw.trim()));

        descriptors.push(RawCpuDescriptor {
            cpu_id,
            has_l3_cache,
            capacity,
        });
    }

    let allowed_mask = fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| parse_cpus_allowed_list(&status));

    Some(CpuTopology::from_descriptors(
        &descriptors,
        allowed_mask.as_deref(),
        available_parallelism,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ParallelMode;

    fn arrow_lake_descriptors() -> Vec<RawCpuDescriptor> {
        let mut descs = Vec::with_capacity(16);
        for cpu_id in 0..=5 {
            descs.push(RawCpuDescriptor {
                cpu_id,
                has_l3_cache: true,
                capacity: Some(1024),
            });
        }
        for cpu_id in 6..=13 {
            descs.push(RawCpuDescriptor {
                cpu_id,
                has_l3_cache: true,
                capacity: Some(741),
            });
        }
        for cpu_id in 14..=15 {
            descs.push(RawCpuDescriptor {
                cpu_id,
                has_l3_cache: false,
                capacity: Some(294),
            });
        }
        descs
    }

    #[test]
    fn topology_parse_cpu_list_valid_ranges_and_singles() {
        assert_eq!(
            parse_cpu_list("0-5,8,10-13\n"),
            Some(vec![0, 1, 2, 3, 4, 5, 8, 10, 11, 12, 13])
        );
        assert_eq!(
            parse_cpu_list("10-12,2,0-3,2,11"),
            Some(vec![0, 1, 2, 3, 10, 11, 12])
        );
        assert_eq!(parse_cpu_list("0"), Some(vec![0]));
        assert_eq!(parse_cpu_list("7-7\r\n"), Some(vec![7]));
        assert_eq!(parse_cpu_list("0-4096").map(|v| v.len()), Some(4097));
        assert_eq!(
            parse_cpus_allowed_list("Name:\ttest\nCpus_allowed_list:\t0-5,14-15\nThreads:\t1\n"),
            Some(vec![0, 1, 2, 3, 4, 5, 14, 15])
        );
    }

    #[test]
    fn topology_parse_cpu_list_rejects_malformed_and_huge_spans() {
        for bad in [
            "", "   \n\t", "5-2", "0-99999", "0-4097", "abc", "1,", ",1", "1,,2", "1-2-3", "-1",
            "+1", "0-+2", "1- ",
        ] {
            assert_eq!(parse_cpu_list(bad), None, "expected None for {bad:?}");
        }
    }

    #[test]
    fn topology_arrow_lake_hybrid_excludes_off_ring_lpe_by_default() {
        let descs = arrow_lake_descriptors();
        let topo = CpuTopology::from_descriptors(&descs, None, 16);

        assert_eq!(topo.online_cpus(), &(0..16).collect::<Vec<u32>>()[..]);
        assert_eq!(topo.allowed_cpus(), &(0..16).collect::<Vec<u32>>()[..]);
        assert_eq!(topo.l3_coherent_cpus(), &(0..14).collect::<Vec<u32>>()[..]);
        assert_eq!(topo.off_ring_cpus(), &[14, 15]);
        assert!(topo.has_off_ring_cores());
        assert!(topo.is_sysfs_detected());
        assert_eq!(topo.available_parallelism(), 16);
        assert_eq!(topo.default_num_threads(), 14);
    }

    #[test]
    fn topology_respects_taskset_pcore_subset() {
        let descs = arrow_lake_descriptors();
        let allowed = [0, 1, 2, 3, 4, 5];
        let topo = CpuTopology::from_descriptors(&descs, Some(&allowed), 6);

        assert_eq!(topo.allowed_cpus(), &allowed);
        assert_eq!(topo.l3_coherent_cpus(), &allowed);
        assert!(topo.off_ring_cpus().is_empty());
        assert!(!topo.has_off_ring_cores());
        assert_eq!(topo.default_num_threads(), 6);
    }

    #[test]
    fn topology_pinned_exclusively_to_off_ring_never_returns_zero() {
        let descs = arrow_lake_descriptors();
        let allowed = [14, 15];
        let topo = CpuTopology::from_descriptors(&descs, Some(&allowed), 2);

        assert!(topo.l3_coherent_cpus().is_empty());
        assert_eq!(topo.off_ring_cpus(), &[14, 15]);
        assert!(topo.has_off_ring_cores());
        assert_eq!(topo.default_num_threads(), 2);
    }

    #[test]
    fn topology_respects_cgroup_quota_below_l3_count() {
        let descs = arrow_lake_descriptors();
        let topo = CpuTopology::from_descriptors(&descs, None, 4);

        assert_eq!(topo.l3_coherent_cpus().len(), 14);
        assert_eq!(topo.available_parallelism(), 4);
        assert_eq!(topo.default_num_threads(), 4);
    }

    #[test]
    fn topology_homogeneous_l3_less_machine_keeps_all_cores() {
        let descs: Vec<RawCpuDescriptor> = (0..8)
            .map(|cpu_id| RawCpuDescriptor {
                cpu_id,
                has_l3_cache: false,
                capacity: None,
            })
            .collect();
        let topo = CpuTopology::from_descriptors(&descs, None, 8);

        assert_eq!(topo.l3_coherent_cpus().len(), 8);
        assert!(topo.off_ring_cpus().is_empty());
        assert!(!topo.has_off_ring_cores());
        assert_eq!(topo.default_num_threads(), 8);
    }

    #[test]
    fn topology_detect_runs_cleanly_on_host_and_miri_fallback() {
        let topo = CpuTopology::detect();
        assert!(topo.default_num_threads() >= 1);
        assert!(topo.available_parallelism() >= 1);
        assert!(!topo.online_cpus().is_empty());
        assert!(!topo.allowed_cpus().is_empty());
        #[cfg(miri)]
        assert!(!topo.is_sysfs_detected());
    }

    #[test]
    fn topology_resolve_num_threads_honors_explicit_and_rejects_invalid() {
        let descs = arrow_lake_descriptors();
        let topo = CpuTopology::from_descriptors(&descs, None, 16);

        let auto_cfg = ParallelismConfig {
            num_threads: None,
            mode: ParallelMode::Auto,
        };
        let limit = std::env::var("RAYON_NUM_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(14);
        assert_eq!(topo.resolve_num_threads(&auto_cfg), Ok(14.min(limit)));

        let explicit_16 = ParallelismConfig {
            num_threads: Some(16),
            mode: ParallelMode::ForceColWise,
        };
        assert_eq!(topo.resolve_num_threads(&explicit_16), Ok(16));

        let explicit_max = ParallelismConfig {
            num_threads: Some(MAX_POOL_THREADS),
            mode: ParallelMode::Auto,
        };
        assert_eq!(
            topo.resolve_num_threads(&explicit_max),
            Ok(MAX_POOL_THREADS)
        );

        let zero_cfg = ParallelismConfig {
            num_threads: Some(0),
            mode: ParallelMode::Auto,
        };
        assert!(matches!(
            topo.resolve_num_threads(&zero_cfg),
            Err(ArborError::InvalidConfig {
                field: "num_threads",
                ..
            })
        ));

        let too_many_cfg = ParallelismConfig {
            num_threads: Some(MAX_POOL_THREADS + 1),
            mode: ParallelMode::Auto,
        };
        assert!(matches!(
            topo.resolve_num_threads(&too_many_cfg),
            Err(ArborError::InvalidConfig {
                field: "num_threads",
                ..
            })
        ));
    }
}
