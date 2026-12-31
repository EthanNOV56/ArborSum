//! Logical CPU, SMT, and cache-hierarchy topology discovery.

#![deny(unsafe_code)]

use std::num::NonZeroUsize;
use std::sync::OnceLock;

use crate::config::ParallelismConfig;
use crate::error::{ArborError, Result};
use crate::parallel::pool::MAX_POOL_THREADS;

/// Maximum span accepted in a single `<start>-<end>` CPU range token.
const MAX_CPU_RANGE_SPAN: u32 = 4096;

/// Maximum total logical CPU entries accumulated while parsing a CPU list.
const MAX_PARSED_CPUS: usize = 65_536;

/// Portable fallback per-core L1 data cache size (`32 KiB`).
const DEFAULT_L1D_BYTES_PER_CORE: usize = 32_768;

/// Portable fallback per-core L2 cache size (`512 KiB`).
const DEFAULT_L2_BYTES_PER_CORE: usize = 524_288;

/// Sanity bounds for detected per-core L1d capacity (`16 KiB..=256 KiB`).
#[cfg_attr(
    not(any(
        all(target_os = "linux", not(miri)),
        all(target_arch = "x86_64", not(miri))
    )),
    allow(dead_code)
)]
const MIN_L1D_BYTES: usize = 16_384;
#[cfg_attr(
    not(any(
        all(target_os = "linux", not(miri)),
        all(target_arch = "x86_64", not(miri))
    )),
    allow(dead_code)
)]
const MAX_L1D_BYTES: usize = 262_144;

/// Sanity bounds for detected per-core L2 capacity (`128 KiB..=16 MiB`).
#[cfg_attr(
    not(any(
        all(target_os = "linux", not(miri)),
        all(target_arch = "x86_64", not(miri))
    )),
    allow(dead_code)
)]
const MIN_L2_BYTES: usize = 131_072;
#[cfg_attr(
    not(any(
        all(target_os = "linux", not(miri)),
        all(target_arch = "x86_64", not(miri))
    )),
    allow(dead_code)
)]
const MAX_L2_BYTES: usize = 16_777_216;

/// Process-wide cached host topology so repeated `CpuTopology::get()` / `detect()` calls perform
/// zero syscalls or architectural queries on hot paths.
static DETECTED: OnceLock<CpuTopology> = OnceLock::new();

/// Process-wide cached `RAYON_NUM_THREADS` environment override so repeated
/// `CpuTopology::resolve_num_threads` calls perform zero OS env lookups or heap allocations.
static CACHED_RAYON_THREADS_ENV: OnceLock<core::result::Result<Option<usize>, ()>> =
    OnceLock::new();

fn cached_rayon_num_threads_env() -> Result<Option<usize>> {
    match *CACHED_RAYON_THREADS_ENV.get_or_init(|| {
        let Some(raw) = std::env::var_os("RAYON_NUM_THREADS") else {
            return Ok(None);
        };
        let limit = raw
            .to_str()
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or(())?;
        Ok(if limit == 0 { None } else { Some(limit) })
    }) {
        Ok(opt) => Ok(opt),
        Err(()) => Err(ArborError::InvalidConfig {
            field: "RAYON_NUM_THREADS",
            reason: "expected a non-negative integer thread count".to_owned(),
        }),
    }
}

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
    /// Minimum logical CPU ID among this CPU's hardware SMT siblings (`thread_siblings_list`),
    /// identifying its physical core when reported by the OS.
    pub core_min_sibling: Option<u32>,
    /// Per-core L1 data cache size in bytes when reported by the OS.
    pub l1d_bytes: Option<usize>,
    /// Per-physical-core L2 cache share in bytes when reported by the OS.
    pub l2_bytes_per_core: Option<usize>,
}

/// Discovered logical CPU, SMT, L1d/L2 cache-hierarchy, and L3-cache coherence topology.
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
    /// Detected physical core count among active coherent CPUs (`>= 1`).
    physical_cores: usize,
    /// Detected hardware SMT threads per physical core (`>= 1`).
    smt_threads_per_core: usize,
    /// Detected L1 data cache capacity per physical core in bytes (fallback `32 KiB`).
    l1d_bytes_per_core: usize,
    /// Detected L2 cache capacity per physical core in bytes (fallback `512 KiB`).
    l2_bytes_per_core: usize,
    /// Whether detailed Linux sysfs topology was successfully parsed.
    sysfs_detected: bool,
}

impl CpuTopology {
    /// Returns a zero-allocation `&'static` reference to the process-wide cached host CPU, SMT,
    /// and cache-hierarchy topology.
    ///
    /// Uses a 3-tier portable strategy initialized once via [`OnceLock`]:
    /// 1. Linux sysfs (`/sys/devices/system/cpu/{online,cpu*/topology,cpu*/cache}` +
    ///    `/proc/self/status` `Cpus_allowed_list`) when running on Linux outside Miri.
    /// 2. Architectural `x86_64` `CPUID` leaves (`0x1F`/`0x0B`/`0x8000_001E` for SMT,
    ///    `0x04`/`0x8000_001D`/`0x8000_0005`/`0x8000_0006` for L1d & L2) on Windows/macOS and
    ///    as a Linux container fallback when sysfs topology/cache files are absent.
    /// 3. Portable fallback (`smt = 1`, `physical_cores = available_parallelism`, `32 KiB` L1d,
    ///    `512 KiB` L2) on other architectures or under Miri isolation.
    #[inline]
    pub fn get() -> &'static Self {
        DETECTED.get_or_init(Self::detect_uncached)
    }

    /// Detects the active CPU, SMT, and cache-hierarchy topology on the current host, returning
    /// an owned clone of [`Self::get`].
    pub fn detect() -> Self {
        Self::get().clone()
    }

    fn detect_uncached() -> Self {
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

        #[cfg(all(target_arch = "x86_64", not(miri)))]
        {
            let (phys, smt, l1d, l2) = detect_x86_cpuid_topology(avail);
            Self::fallback_with_hierarchy(avail, phys, smt, l1d, l2)
        }

        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        Self::fallback(avail)
    }

    /// Constructs a portable fallback topology when sysfs and CPUID inspection are unavailable.
    #[cfg_attr(all(target_arch = "x86_64", not(miri)), allow(dead_code))]
    fn fallback(available_parallelism: usize) -> Self {
        let avail = available_parallelism.max(1);
        Self::fallback_with_hierarchy(
            avail,
            avail,
            1,
            DEFAULT_L1D_BYTES_PER_CORE,
            DEFAULT_L2_BYTES_PER_CORE,
        )
    }

    /// Constructs a fallback topology with explicitly detected SMT and L1d/L2 hierarchy values.
    fn fallback_with_hierarchy(
        available_parallelism: usize,
        physical_cores: usize,
        smt_threads_per_core: usize,
        l1d_bytes_per_core: usize,
        l2_bytes_per_core: usize,
    ) -> Self {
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
            physical_cores: physical_cores.max(1),
            smt_threads_per_core: smt_threads_per_core.max(1),
            l1d_bytes_per_core: if l1d_bytes_per_core == 0 {
                DEFAULT_L1D_BYTES_PER_CORE
            } else {
                l1d_bytes_per_core
            },
            l2_bytes_per_core: if l2_bytes_per_core == 0 {
                DEFAULT_L2_BYTES_PER_CORE
            } else {
                l2_bytes_per_core
            },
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
            return Self::fallback_with_hierarchy(
                avail,
                avail,
                1,
                DEFAULT_L1D_BYTES_PER_CORE,
                DEFAULT_L2_BYTES_PER_CORE,
            );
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
                if last.core_min_sibling.is_none() {
                    last.core_min_sibling = desc.core_min_sibling;
                }
                if last.l1d_bytes.is_none() {
                    last.l1d_bytes = desc.l1d_bytes;
                }
                if last.l2_bytes_per_core.is_none() {
                    last.l2_bytes_per_core = desc.l2_bytes_per_core;
                }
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

        let (l3_coherent_cpus, off_ring_cpus, active_descriptors) = if any_machine_l3 {
            let mut l3 = Vec::with_capacity(allowed_descriptors.len());
            let mut off_ring = Vec::new();
            let mut active_descs = Vec::with_capacity(allowed_descriptors.len());
            for &desc in &allowed_descriptors {
                if desc.has_l3_cache {
                    l3.push(desc.cpu_id);
                    active_descs.push(desc);
                } else {
                    off_ring.push(desc.cpu_id);
                }
            }
            if active_descs.is_empty() {
                active_descs.extend(allowed_descriptors.iter().copied());
            }
            (l3, off_ring, active_descs)
        } else {
            (allowed_cpus.clone(), Vec::new(), allowed_descriptors)
        };

        // Derive physical core count and max SMT siblings from active descriptors.
        let mut core_ids: Vec<u32> = active_descriptors
            .iter()
            .map(|d| d.core_min_sibling.unwrap_or(d.cpu_id))
            .collect();
        core_ids.sort_unstable();
        let mut distinct_cores = 0usize;
        let mut max_siblings = 1usize;
        let mut i = 0usize;
        while i < core_ids.len() {
            let cid = core_ids[i];
            let mut run = 1usize;
            while i + run < core_ids.len() && core_ids[i + run] == cid {
                run += 1;
            }
            distinct_cores += 1;
            if run > max_siblings {
                max_siblings = run;
            }
            i += run;
        }
        let any_sibling_info = active_descriptors
            .iter()
            .any(|d| d.core_min_sibling.is_some());

        #[cfg_attr(
            not(all(target_os = "linux", target_arch = "x86_64", not(miri))),
            allow(unused_mut)
        )]
        let mut physical_cores = distinct_cores.min(avail).max(1);
        #[cfg_attr(
            not(all(target_os = "linux", target_arch = "x86_64", not(miri))),
            allow(unused_mut)
        )]
        let mut smt_threads_per_core = max_siblings.clamp(1, avail);

        // Conservative minimum across active cores handles heterogeneous L1d/L2 safely.
        #[cfg_attr(
            not(all(target_os = "linux", target_arch = "x86_64", not(miri))),
            allow(unused_mut)
        )]
        let mut l1d_bytes_opt = active_descriptors
            .iter()
            .filter_map(|d| d.l1d_bytes)
            .min()
            .map(|b| b.clamp(MIN_L1D_BYTES, MAX_L1D_BYTES));
        #[cfg_attr(
            not(all(target_os = "linux", target_arch = "x86_64", not(miri))),
            allow(unused_mut)
        )]
        let mut l2_bytes_opt = active_descriptors
            .iter()
            .filter_map(|d| d.l2_bytes_per_core)
            .min()
            .map(|b| b.clamp(MIN_L2_BYTES, MAX_L2_BYTES));

        // On Linux containers where sysfs exposes CPU IDs but omits sibling/cache files,
        // supplement missing hierarchy fields via architectural x86_64 CPUID.
        #[cfg(all(target_os = "linux", target_arch = "x86_64", not(miri)))]
        if !any_sibling_info || l1d_bytes_opt.is_none() || l2_bytes_opt.is_none() {
            let (cpuid_phys, cpuid_smt, cpuid_l1d, cpuid_l2) =
                detect_x86_cpuid_topology(active_descriptors.len().min(avail).max(1));
            if !any_sibling_info {
                physical_cores = cpuid_phys;
                smt_threads_per_core = cpuid_smt;
            }
            if l1d_bytes_opt.is_none() {
                l1d_bytes_opt = Some(cpuid_l1d);
            }
            if l2_bytes_opt.is_none() {
                l2_bytes_opt = Some(cpuid_l2);
            }
        }
        let _ = any_sibling_info;

        let l1d_bytes_per_core = l1d_bytes_opt.unwrap_or(DEFAULT_L1D_BYTES_PER_CORE);
        let l2_bytes_per_core = l2_bytes_opt.unwrap_or(DEFAULT_L2_BYTES_PER_CORE);

        Self {
            online_cpus,
            allowed_cpus,
            l3_coherent_cpus,
            off_ring_cpus,
            available_parallelism: avail,
            physical_cores,
            smt_threads_per_core,
            l1d_bytes_per_core,
            l2_bytes_per_core,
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
    pub const fn available_parallelism(&self) -> usize {
        self.available_parallelism
    }

    /// Detected physical core count among active coherent CPUs (`>= 1`).
    #[inline]
    pub const fn physical_cores(&self) -> usize {
        self.physical_cores
    }

    /// Detected hardware SMT threads per physical core (`>= 1`).
    #[inline]
    pub const fn smt_threads_per_core(&self) -> usize {
        self.smt_threads_per_core
    }

    /// Detected L1 data cache capacity per physical core in bytes (fallback `32 KiB`).
    #[inline]
    pub const fn l1d_bytes_per_core(&self) -> usize {
        self.l1d_bytes_per_core
    }

    /// Detected L2 cache capacity per physical core in bytes (fallback `512 KiB`).
    #[inline]
    pub const fn l2_bytes_per_core(&self) -> usize {
        self.l2_bytes_per_core
    }

    /// First-principles effective L1d budget per active worker thread, accounting for SMT
    /// sharing whenever `active_threads` exceeds `self.physical_cores()`.
    #[inline]
    pub const fn effective_l1d_per_thread(&self, active_threads: usize) -> usize {
        let phys = if self.physical_cores == 0 {
            1
        } else {
            self.physical_cores
        };
        if active_threads <= phys {
            self.l1d_bytes_per_core
        } else {
            let ways = active_threads.div_ceil(phys);
            let smt = if ways > self.smt_threads_per_core {
                self.smt_threads_per_core
            } else {
                ways
            };
            self.l1d_bytes_per_core / if smt == 0 { 1 } else { smt }
        }
    }

    /// First-principles effective L2 budget per active worker thread, accounting for SMT
    /// sharing whenever `active_threads` exceeds `self.physical_cores()`.
    #[inline]
    pub const fn effective_l2_per_thread(&self, active_threads: usize) -> usize {
        let phys = if self.physical_cores == 0 {
            1
        } else {
            self.physical_cores
        };
        if active_threads <= phys {
            self.l2_bytes_per_core
        } else {
            let ways = active_threads.div_ceil(phys);
            let smt = if ways > self.smt_threads_per_core {
                self.smt_threads_per_core
            } else {
                ways
            };
            self.l2_bytes_per_core / if smt == 0 { 1 } else { smt }
        }
    }

    /// Returns `true` if the current allowed CPU set contains off-ring L3-less cores.
    #[inline]
    pub fn has_off_ring_cores(&self) -> bool {
        !self.off_ring_cpus.is_empty()
    }

    /// Returns `true` if detailed Linux sysfs CPU topology was parsed successfully.
    #[inline]
    pub const fn is_sysfs_detected(&self) -> bool {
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
                match cached_rayon_num_threads_env()? {
                    Some(limit) => Ok(default.min(limit)),
                    None => Ok(default),
                }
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

/// Parses a Linux sysfs cache size string such as `"32K"`, `"512K"`, `"1M"`, `"2048K"`, or
/// raw byte count `"32768"` into bytes.
#[cfg_attr(not(all(target_os = "linux", not(miri))), allow(dead_code))]
pub(crate) fn parse_cache_size_bytes(raw: &str) -> Option<usize> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let last = trimmed.as_bytes()[trimmed.len() - 1];
    let (digits, mult) = match last {
        b'K' | b'k' => (&trimmed[..trimmed.len() - 1], 1024usize),
        b'M' | b'm' => (&trimmed[..trimmed.len() - 1], 1024usize * 1024),
        b'G' | b'g' => (&trimmed[..trimmed.len() - 1], 1024usize * 1024 * 1024),
        b'0'..=b'9' => (trimmed, 1usize),
        _ => return None,
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let val = digits.parse::<usize>().ok()?;
    if val == 0 {
        return None;
    }
    val.checked_mul(mult)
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

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline]
#[allow(unsafe_code, unused_unsafe)]
fn cpuid_count(leaf: u32, subleaf: u32) -> core::arch::x86_64::CpuidResult {
    // SAFETY: CPUID is unconditionally baseline on all x86_64 targets and reads architectural
    // identification registers with no memory access or aliasing side effects.
    unsafe { core::arch::x86_64::__cpuid_count(leaf, subleaf) }
}

/// Portable architectural `x86_64` `CPUID` discovery for SMT ways and per-core L1d/L2 capacities.
///
/// Uses only standard architectural leaves (`0x1F`, `0x0B`, `0x8000_001E`, `0x04`, `0x8000_001D`,
/// `0x8000_0005`, `0x8000_0006`) with zero CPU-model or vendor-string sniffing.
#[cfg(all(target_arch = "x86_64", not(miri)))]
fn detect_x86_cpuid_topology(avail: usize) -> (usize, usize, usize, usize) {
    let avail = avail.max(1);
    let max_basic = cpuid_count(0, 0).eax;
    let max_ext = cpuid_count(0x8000_0000, 0).eax;

    // 1. SMT threads per physical core via Leaf 0x1F -> 0x0B -> 0x8000_001E.
    let mut smt = 0usize;
    if max_basic >= 0x1F {
        let r = cpuid_count(0x1F, 0);
        if ((r.ecx >> 8) & 0xFF) == 1 && (r.ebx & 0xFFFF) != 0 {
            smt = (r.ebx & 0xFFFF) as usize;
        }
    }
    if smt == 0 && max_basic >= 0x0B {
        let r = cpuid_count(0x0B, 0);
        if ((r.ecx >> 8) & 0xFF) == 1 && (r.ebx & 0xFFFF) != 0 {
            smt = (r.ebx & 0xFFFF) as usize;
        }
    }
    if smt == 0 && max_ext >= 0x8000_001E {
        let r = cpuid_count(0x8000_001E, 0);
        let tpc = (((r.ebx >> 8) & 0xFF) as usize) + 1;
        if tpc >= 1 {
            smt = tpc;
        }
    }
    let smt = smt.clamp(1, avail);
    let physical_cores = (avail / smt).max(1);

    // 2. Deterministic cache parameters via Leaf 0x04 (fallback Leaf 0x8000_001D).
    let mut l1d_bytes: Option<usize> = None;
    let mut l2_bytes: Option<usize> = None;

    let cache_leaf = if max_basic >= 0x04 && (cpuid_count(0x04, 0).eax & 0x1F) != 0 {
        Some(0x04u32)
    } else if max_ext >= 0x8000_001D && (cpuid_count(0x8000_001D, 0).eax & 0x1F) != 0 {
        Some(0x8000_001Du32)
    } else {
        None
    };

    if let Some(leaf) = cache_leaf {
        for subleaf in 0..16u32 {
            let r = cpuid_count(leaf, subleaf);
            let cache_type = r.eax & 0x1F;
            if cache_type == 0 {
                break;
            }
            let level = (r.eax >> 5) & 0x7;
            // Cache types: 1 = Data, 2 = Instruction, 3 = Unified.
            if cache_type != 1 && cache_type != 3 {
                continue;
            }
            let ways = (((r.ebx >> 22) & 0x3FF) as usize) + 1;
            let parts = (((r.ebx >> 12) & 0x3FF) as usize) + 1;
            let line = ((r.ebx & 0xFFF) as usize) + 1;
            let sets = (r.ecx as usize) + 1;
            let total_bytes = ways
                .saturating_mul(parts)
                .saturating_mul(line)
                .saturating_mul(sets);
            if total_bytes == 0 {
                continue;
            }
            let logical_sharing = (((r.eax >> 14) & 0xFFF) as usize) + 1;
            let cores_sharing = (logical_sharing / smt.max(1)).max(1);
            let per_core = (total_bytes / cores_sharing).max(1);
            if level == 1 && cache_type == 1 && l1d_bytes.is_none() {
                l1d_bytes = Some(per_core);
            } else if level == 2 && l2_bytes.is_none() {
                l2_bytes = Some(per_core);
            }
        }
    }

    // 3. Extended L1/L2 legacy fallback leaves (0x8000_0005 / 0x8000_0006).
    if l1d_bytes.is_none() && max_ext >= 0x8000_0005 {
        let kb = (cpuid_count(0x8000_0005, 0).ecx >> 24) as usize;
        if kb > 0 {
            l1d_bytes = Some(kb.saturating_mul(1024));
        }
    }
    if l2_bytes.is_none() && max_ext >= 0x8000_0006 {
        let kb = ((cpuid_count(0x8000_0006, 0).ecx >> 16) & 0xFFFF) as usize;
        if kb > 0 {
            l2_bytes = Some(kb.saturating_mul(1024));
        }
    }

    let l1d = l1d_bytes
        .map(|b| b.clamp(MIN_L1D_BYTES, MAX_L1D_BYTES))
        .unwrap_or(DEFAULT_L1D_BYTES_PER_CORE);
    let l2 = l2_bytes
        .map(|b| b.clamp(MIN_L2_BYTES, MAX_L2_BYTES))
        .unwrap_or(DEFAULT_L2_BYTES_PER_CORE);

    (physical_cores, smt, l1d, l2)
}

#[cfg(all(target_os = "linux", not(miri)))]
fn detect_linux_sysfs(available_parallelism: usize) -> Option<CpuTopology> {
    use std::fs;
    use std::io::ErrorKind;

    let online_raw = fs::read_to_string("/sys/devices/system/cpu/online").ok()?;
    let online_ids = parse_cpu_list(&online_raw)?;

    // First pass: gather per-CPU thread-sibling core identifier so clustered L2 sharing
    // can divide shared L2 size by distinct physical cores cleanly.
    let mut cpu_core_min: Vec<(u32, Option<u32>)> = Vec::with_capacity(online_ids.len());
    for &cpu_id in &online_ids {
        let sib_path = format!("/sys/devices/system/cpu/cpu{cpu_id}/topology/thread_siblings_list");
        let core_min = fs::read_to_string(&sib_path)
            .ok()
            .and_then(|raw| parse_cpu_list(&raw))
            .and_then(|list| list.first().copied());
        cpu_core_min.push((cpu_id, core_min));
    }

    let lookup_core_min = |id: u32| -> u32 {
        cpu_core_min
            .binary_search_by_key(&id, |&(c, _)| c)
            .ok()
            .and_then(|idx| cpu_core_min[idx].1)
            .unwrap_or(id)
    };

    let mut descriptors = Vec::with_capacity(online_ids.len());
    for &(cpu_id, core_min_sibling) in &cpu_core_min {
        let mut has_l3_cache = false;
        let mut l1d_bytes = None;
        let mut l2_bytes_per_core = None;

        for index in 0..=5u32 {
            let level_path =
                format!("/sys/devices/system/cpu/cpu{cpu_id}/cache/index{index}/level");
            let Ok(level_raw) = fs::read_to_string(&level_path) else {
                continue;
            };
            let level = level_raw.trim();
            let shared_path =
                format!("/sys/devices/system/cpu/cpu{cpu_id}/cache/index{index}/shared_cpu_list");

            match level {
                "1" => {
                    let type_path =
                        format!("/sys/devices/system/cpu/cpu{cpu_id}/cache/index{index}/type");
                    let is_data = fs::read_to_string(&type_path)
                        .map(|t| t.trim() == "Data")
                        .unwrap_or(false);
                    if is_data && l1d_bytes.is_none() {
                        let size_path =
                            format!("/sys/devices/system/cpu/cpu{cpu_id}/cache/index{index}/size");
                        l1d_bytes = fs::read_to_string(&size_path)
                            .ok()
                            .and_then(|raw| parse_cache_size_bytes(&raw));
                    }
                }
                "2" => {
                    if l2_bytes_per_core.is_none() {
                        let size_path =
                            format!("/sys/devices/system/cpu/cpu{cpu_id}/cache/index{index}/size");
                        if let Some(total_l2) = fs::read_to_string(&size_path)
                            .ok()
                            .and_then(|raw| parse_cache_size_bytes(&raw))
                        {
                            let sharing_cores = fs::read_to_string(&shared_path)
                                .ok()
                                .and_then(|raw| parse_cpu_list(&raw))
                                .map(|cpus| {
                                    let mut cores: Vec<u32> =
                                        cpus.into_iter().map(&lookup_core_min).collect();
                                    cores.sort_unstable();
                                    cores.dedup();
                                    cores.len().max(1)
                                })
                                .unwrap_or(1);
                            l2_bytes_per_core = Some((total_l2 / sharing_cores).max(1));
                        }
                    }
                }
                "3" => {
                    let shared_valid = match fs::read_to_string(&shared_path) {
                        Ok(shared_raw) => parse_cpu_list(&shared_raw).is_some(),
                        Err(err) if err.kind() == ErrorKind::NotFound => true,
                        Err(_) => false,
                    };
                    if shared_valid {
                        has_l3_cache = true;
                    }
                }
                _ => {}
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
            core_min_sibling,
            l1d_bytes,
            l2_bytes_per_core,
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
                core_min_sibling: Some(cpu_id),
                l1d_bytes: Some(49_152),
                l2_bytes_per_core: Some(3_145_728),
            });
        }
        for cpu_id in 6..=13 {
            descs.push(RawCpuDescriptor {
                cpu_id,
                has_l3_cache: true,
                capacity: Some(741),
                core_min_sibling: Some(cpu_id),
                l1d_bytes: Some(32_768),
                l2_bytes_per_core: Some(1_048_576),
            });
        }
        for cpu_id in 14..=15 {
            descs.push(RawCpuDescriptor {
                cpu_id,
                has_l3_cache: false,
                capacity: Some(294),
                core_min_sibling: Some(cpu_id),
                l1d_bytes: Some(32_768),
                l2_bytes_per_core: Some(1_048_576),
            });
        }
        descs
    }

    #[test]
    fn topology_parse_cache_size_bytes_valid_and_invalid() {
        assert_eq!(parse_cache_size_bytes("32K\n"), Some(32_768));
        assert_eq!(parse_cache_size_bytes("48K"), Some(49_152));
        assert_eq!(parse_cache_size_bytes("512k"), Some(524_288));
        assert_eq!(parse_cache_size_bytes("1M"), Some(1_048_576));
        assert_eq!(parse_cache_size_bytes("65536"), Some(65_536));
        for bad in ["", "  ", "0K", "0", "32KB", "-32K", "abc", "M"] {
            assert_eq!(
                parse_cache_size_bytes(bad),
                None,
                "expected None for {bad:?}"
            );
        }
    }

    #[test]
    fn topology_smt_and_effective_cache_budget_formulas() {
        // 8 physical cores x 2-way SMT (16 logical CPUs), 32 KiB L1d, 1 MiB L2 per core.
        let mut descs = Vec::with_capacity(16);
        for core in 0..8u32 {
            for sib in [core, core + 8] {
                descs.push(RawCpuDescriptor {
                    cpu_id: sib,
                    has_l3_cache: true,
                    capacity: None,
                    core_min_sibling: Some(core),
                    l1d_bytes: Some(32_768),
                    l2_bytes_per_core: Some(1_048_576),
                });
            }
        }
        let topo = CpuTopology::from_descriptors(&descs, None, 16);
        assert_eq!(topo.physical_cores(), 8);
        assert_eq!(topo.smt_threads_per_core(), 2);
        assert_eq!(topo.l1d_bytes_per_core(), 32_768);
        assert_eq!(topo.l2_bytes_per_core(), 1_048_576);

        assert_eq!(topo.effective_l1d_per_thread(1), 32_768);
        assert_eq!(topo.effective_l1d_per_thread(8), 32_768);
        assert_eq!(topo.effective_l1d_per_thread(9), 16_384);
        assert_eq!(topo.effective_l1d_per_thread(16), 16_384);
        assert_eq!(topo.effective_l1d_per_thread(32), 16_384);

        assert_eq!(topo.effective_l2_per_thread(1), 1_048_576);
        assert_eq!(topo.effective_l2_per_thread(8), 1_048_576);
        assert_eq!(topo.effective_l2_per_thread(16), 524_288);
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
                core_min_sibling: Some(cpu_id),
                l1d_bytes: Some(32_768),
                l2_bytes_per_core: Some(524_288),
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
        assert!(topo.physical_cores() >= 1);
        assert!(topo.smt_threads_per_core() >= 1);
        assert!(topo.l1d_bytes_per_core() >= 16_384);
        assert!(topo.l2_bytes_per_core() >= 131_072);
        assert!(topo.effective_l1d_per_thread(topo.default_num_threads()) >= 8_192);
        assert!(topo.effective_l2_per_thread(topo.default_num_threads()) >= 65_536);
        assert!(!topo.online_cpus().is_empty());
        assert!(!topo.allowed_cpus().is_empty());
        assert_eq!(topo, CpuTopology::detect());
        #[cfg(miri)]
        {
            assert!(!topo.is_sysfs_detected());
            assert_eq!(topo.smt_threads_per_core(), 1);
            assert_eq!(topo.l1d_bytes_per_core(), DEFAULT_L1D_BYTES_PER_CORE);
            assert_eq!(topo.l2_bytes_per_core(), DEFAULT_L2_BYTES_PER_CORE);
        }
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
