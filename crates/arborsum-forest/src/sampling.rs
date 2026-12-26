//! Clustered, stratified, and paired half-sample subsampling for ArborSum forests.
//!
//! This module implements deterministic (`0`-ULP `1T == NT`), zero-allocation per-tree
//! sampling across all combinations of:
//! - [`SamplingStrategy::Uniform`], [`SamplingStrategy::Clustered`], and
//!   [`SamplingStrategy::Stratified`],
//! - bootstrap (with replacement) and subsampling (without replacement),
//! - optional [`HonestConfig`] disjoint structure ($I_1$) / estimation ($I_2$) partitioning
//!   (guaranteeing **zero cluster overlap** across $I_1$ and $I_2$ under `Clustered` sampling,
//!   and exact per-stratum representation across $I_1$ and $I_2$ under `Stratified` sampling),
//! - optional `paired_group_size: Option<usize>` grouping consecutive trees into paired
//!   half-sample groups sharing a deterministic outer half-sample $H_g$, exposed via
//!   [`TreeGroupProvenance`].

use core::ops::Range;

use arborsum_core::{ArborError, Result, Xoshiro256PlusPlus};

use crate::builder::resolve_honest_sizes;
use crate::config::{HonestConfig, SubsampleSpec};
use crate::exact::TreeSampleSplit;

/// Domain separation mask for per-group outer half-sample PRNG streams.
const GROUP_HALF_SAMPLE_STREAM_MASK: u64 = 0x51A7_9C3B_2D4E_8F13;

/// Row-level sampling geometry for forest tree construction.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum SamplingStrategy {
    /// Independent uniform row sampling (default).
    #[default]
    Uniform,
    /// Cluster-level sampling where all rows sharing a cluster ID are sampled or excluded
    /// together as an atomic unit.
    ///
    /// When combined with [`HonestConfig`], whole clusters are partitioned into disjoint
    /// structure ($I_1$) and estimation ($I_2$) sets, guaranteeing **zero cluster overlap**
    /// between $I_1$ and $I_2$.
    Clustered {
        /// Per-row cluster identifier (`len == n_rows`). Arbitrary `u32` labels are accepted
        /// and canonicalized in strictly ascending order.
        cluster_ids: Vec<u32>,
    },
    /// Stratified sampling preserving per-stratum proportions across every tree's subsample
    /// (and across $I_1$ / $I_2$ when combined with [`HonestConfig`]).
    Stratified {
        /// Per-row stratum identifier (`len == n_rows`). Arbitrary `u32` labels are accepted
        /// and canonicalized in strictly ascending order.
        strata: Vec<u32>,
    },
}

/// Per-tree paired-group and outer half-sample provenance metadata exposed alongside
/// [`ForestLeafMembership`](crate::ForestLeafMembership).
///
/// When `paired_group_size == Some(g)` (`g >= 2`), trees `0..n_trees` are partitioned into
/// `n_groups = n_trees / g` consecutive groups (`group_id = tree_idx / g`). Every tree in group
/// `group_id` draws its structure (and optional honest estimation) rows strictly from that group's
/// deterministic outer half-sample stored in compact CSR format.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeGroupProvenance {
    n_trees: usize,
    n_train_rows: usize,
    paired_group_size: usize,
    n_groups: usize,
    tree_group_ids: Vec<u32>,
    group_half_sample_indptr: Vec<usize>,
    group_half_sample_rows: Vec<u32>,
}

impl TreeGroupProvenance {
    /// Number of logical trees covered by this provenance record.
    #[inline]
    pub fn n_trees(&self) -> usize {
        self.n_trees
    }

    /// Number of training rows indexed by the outer half-samples.
    #[inline]
    pub fn n_train_rows(&self) -> usize {
        self.n_train_rows
    }

    /// Configured number of consecutive trees per paired half-sample group (`>= 2`).
    #[inline]
    pub fn paired_group_size(&self) -> usize {
        self.paired_group_size
    }

    /// Total number of paired groups (`n_trees / paired_group_size`).
    #[inline]
    pub fn n_groups(&self) -> usize {
        self.n_groups
    }

    /// Per-tree group index in `0..n_groups` (`len == n_trees`).
    #[inline]
    pub fn tree_group_ids(&self) -> &[u32] {
        &self.tree_group_ids
    }

    /// Returns the group index `0..n_groups` for logical tree `tree_idx`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidData`] if `tree_idx >= self.n_trees()`.
    #[inline]
    pub fn tree_group_id(&self, tree_idx: usize) -> Result<u32> {
        if tree_idx >= self.n_trees {
            return Err(ArborError::InvalidData {
                context: "TreeGroupProvenance::tree_group_id",
                reason: format!("tree_idx {tree_idx} out of range 0..{}", self.n_trees),
            });
        }
        Ok(self.tree_group_ids[tree_idx])
    }

    /// Returns the contiguous range of logical tree indices belonging to `group_id`.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidData`] if `group_id >= self.n_groups()`.
    #[inline]
    pub fn group_trees(&self, group_id: usize) -> Result<Range<usize>> {
        if group_id >= self.n_groups {
            return Err(ArborError::InvalidData {
                context: "TreeGroupProvenance::group_trees",
                reason: format!("group_id {group_id} out of range 0..{}", self.n_groups),
            });
        }
        let start = group_id * self.paired_group_size;
        Ok(start..start + self.paired_group_size)
    }

    /// CSR offset array (`len == n_groups + 1`) into [`Self::group_half_sample_rows`].
    #[inline]
    pub fn group_half_sample_indptr(&self) -> &[usize] {
        &self.group_half_sample_indptr
    }

    /// Flat array of strictly ascending training row IDs forming each group's outer half-sample.
    #[inline]
    pub fn group_half_sample_rows(&self) -> &[u32] {
        &self.group_half_sample_rows
    }

    /// Returns the strictly ascending training row IDs in `group_id`'s outer half-sample.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidData`] if `group_id >= self.n_groups()`.
    #[inline]
    pub fn group_half_sample(&self, group_id: usize) -> Result<&[u32]> {
        if group_id >= self.n_groups {
            return Err(ArborError::InvalidData {
                context: "TreeGroupProvenance::group_half_sample",
                reason: format!("group_id {group_id} out of range 0..{}", self.n_groups),
            });
        }
        let start = self.group_half_sample_indptr[group_id];
        let end = self.group_half_sample_indptr[group_id + 1];
        Ok(&self.group_half_sample_rows[start..end])
    }

    /// Returns the outer half-sample shared by `tree_idx`'s paired group.
    ///
    /// # Errors
    /// Returns [`ArborError::InvalidData`] if `tree_idx >= self.n_trees()`.
    #[inline]
    pub fn tree_outer_half_sample(&self, tree_idx: usize) -> Result<&[u32]> {
        let gid = self.tree_group_id(tree_idx)? as usize;
        self.group_half_sample(gid)
    }
}

/// Validates `paired_group_size` against `n_trees`.
pub(crate) fn validate_paired_group_size(
    paired_group_size: Option<usize>,
    n_trees: u32,
) -> Result<()> {
    if let Some(g) = paired_group_size {
        if g < 2 {
            return Err(ArborError::InvalidConfig {
                field: "paired_group_size",
                reason: format!("must be >= 2 when specified, got {g}"),
            });
        }
        let nt = n_trees as usize;
        if !nt.is_multiple_of(g) {
            return Err(ArborError::InvalidConfig {
                field: "paired_group_size",
                reason: format!(
                    "n_trees ({nt}) must be an exact multiple of paired_group_size ({g})"
                ),
            });
        }
    }
    Ok(())
}

/// Builds a canonical CSR index mapping each unique sorted `u32` label to its ascending row IDs.
fn canonicalize_groups(
    labels: &[u32],
    n_rows: usize,
    context: &'static str,
) -> Result<(Vec<usize>, Vec<u32>, Vec<usize>)> {
    if labels.len() != n_rows {
        return Err(ArborError::ShapeMismatch {
            context,
            expected: n_rows,
            actual: labels.len(),
        });
    }
    if n_rows == 0 {
        return Err(ArborError::InvalidData {
            context,
            reason: "n_rows must be >= 1, got 0".to_string(),
        });
    }

    let mut unique: Vec<u32> = labels.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let n_groups = unique.len();

    let mut counts = vec![0usize; n_groups];
    let mut row_group = Vec::with_capacity(n_rows);
    for &lbl in labels {
        let gid = unique
            .binary_search(&lbl)
            .expect("label came from unique set");
        counts[gid] += 1;
        row_group.push(gid);
    }

    let mut indptr = Vec::with_capacity(n_groups + 1);
    indptr.push(0usize);
    let mut cursor = 0usize;
    for &c in &counts {
        cursor += c;
        indptr.push(cursor);
    }

    let mut pos = indptr[..n_groups].to_vec();
    let mut rows = vec![0u32; n_rows];
    for (r, &gid) in row_group.iter().enumerate() {
        let idx = pos[gid];
        pos[gid] = idx + 1;
        rows[idx] = r as u32;
    }

    Ok((indptr, rows, counts))
}

/// Largest-remainder (Hamilton) apportionment of `total` seats across `sizes`, enforcing
/// `min_per_group` per group and optional `cap_to_size` (for without-replacement draws).
fn apportion_proportional(
    sizes: &[usize],
    total: usize,
    min_per_group: usize,
    cap_to_size: bool,
    context: &'static str,
) -> Result<Vec<usize>> {
    let n_groups = sizes.len();
    if n_groups == 0 {
        return Err(ArborError::InvalidData {
            context,
            reason: "cannot apportion across 0 groups".to_string(),
        });
    }
    let min_required =
        n_groups
            .checked_mul(min_per_group)
            .ok_or_else(|| ArborError::InvalidData {
                context,
                reason: "minimum group requirement overflowed usize".to_string(),
            })?;
    if total < min_required {
        return Err(ArborError::InvalidData {
            context,
            reason: format!(
                "target sample size ({total}) is smaller than required minimum ({min_required}) across {n_groups} strata"
            ),
        });
    }
    let total_pop: usize = sizes.iter().sum();
    if total_pop == 0 {
        return Err(ArborError::InvalidData {
            context,
            reason: "total population across strata is 0".to_string(),
        });
    }
    if cap_to_size {
        if total > total_pop {
            return Err(ArborError::InvalidData {
                context,
                reason: format!(
                    "without-replacement draw size ({total}) exceeds population ({total_pop})"
                ),
            });
        }
        for (g, &sz) in sizes.iter().enumerate() {
            if sz < min_per_group {
                return Err(ArborError::InvalidData {
                    context,
                    reason: format!("stratum {g} has size {sz} < required minimum {min_per_group}"),
                });
            }
        }
    }

    let mut alloc = vec![0usize; n_groups];
    let mut rem_order: Vec<(usize, f64)> = Vec::with_capacity(n_groups);
    let mut assigned = 0usize;

    for (g, &sz) in sizes.iter().enumerate() {
        let exact = (total as f64) * (sz as f64) / (total_pop as f64);
        let floor_val = exact.floor() as usize;
        let mut base = floor_val.max(min_per_group);
        if cap_to_size {
            base = base.min(sz);
        }
        alloc[g] = base;
        assigned += base;
        rem_order.push((g, exact - (floor_val as f64)));
    }

    if assigned < total {
        let mut need = total - assigned;
        // Distribute remaining seats to largest fractional remainders (tie-break ascending group ID).
        rem_order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        while need > 0 {
            let mut progressed = false;
            for &(g, _) in &rem_order {
                if need == 0 {
                    break;
                }
                if !cap_to_size || alloc[g] < sizes[g] {
                    alloc[g] += 1;
                    need -= 1;
                    progressed = true;
                }
            }
            if !progressed {
                return Err(ArborError::InvalidData {
                    context,
                    reason: "unable to satisfy stratified apportionment capacity".to_string(),
                });
            }
        }
    } else if assigned > total {
        // Trim excess seats introduced by clamping small strata up to `min_per_group`,
        // removing from strata with smallest fractional remainders that sit above `min_per_group`.
        let mut excess = assigned - total;
        rem_order.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
        while excess > 0 {
            let mut progressed = false;
            for &(g, _) in &rem_order {
                if excess == 0 {
                    break;
                }
                if alloc[g] > min_per_group {
                    alloc[g] -= 1;
                    excess -= 1;
                    progressed = true;
                }
            }
            if !progressed {
                return Err(ArborError::InvalidData {
                    context,
                    reason: "unable to balance stratified apportionment minimum".to_string(),
                });
            }
        }
    }

    Ok(alloc)
}

/// Selects `k` indices from `0..n` without replacement in strictly ascending order via
/// Knuth Algorithm S.
#[inline]
fn knuth_select_indices(n: usize, k: usize, rng: &mut Xoshiro256PlusPlus, out: &mut [u32]) {
    debug_assert!(k <= n && out.len() >= k);
    let mut pos = 0usize;
    for i in 0..n {
        let needed = k - pos;
        if needed == 0 {
            break;
        }
        let remaining = n - i;
        if rng.next_usize_below(remaining) < needed {
            out[pos] = i as u32;
            pos += 1;
        }
    }
    debug_assert_eq!(pos, k);
}

/// Selects `k` elements from `src` without replacement preserving source order.
#[inline]
fn knuth_select_from_slice(src: &[u32], k: usize, rng: &mut Xoshiro256PlusPlus, out: &mut [u32]) {
    let n = src.len();
    debug_assert!(k <= n && out.len() >= k);
    let mut pos = 0usize;
    for (i, &val) in src.iter().enumerate() {
        let needed = k - pos;
        if needed == 0 {
            break;
        }
        let remaining = n - i;
        if rng.next_usize_below(remaining) < needed {
            out[pos] = val;
            pos += 1;
        }
    }
    debug_assert_eq!(pos, k);
}

/// Partitions `src` (length `n`) into disjoint `out1` (length `k1`) and `out2` (length `n - k1`),
/// preserving source order in both outputs.
#[inline]
fn knuth_partition_slice(
    src: &[u32],
    k1: usize,
    rng: &mut Xoshiro256PlusPlus,
    out1: &mut [u32],
    out2: &mut [u32],
) {
    let n = src.len();
    debug_assert!(k1 <= n && out1.len() >= k1 && out2.len() >= n - k1);
    let mut pos1 = 0usize;
    let mut pos2 = 0usize;
    for (i, &val) in src.iter().enumerate() {
        let need1 = k1 - pos1;
        let rem = n - i;
        if need1 > 0 && rng.next_usize_below(rem) < need1 {
            out1[pos1] = val;
            pos1 += 1;
        } else {
            out2[pos2] = val;
            pos2 += 1;
        }
    }
    debug_assert_eq!(pos1, k1);
    debug_assert_eq!(pos2, n - k1);
}

/// Internal canonicalized strategy details stored inside [`PreparedSamplingContext`].
#[derive(Clone, Debug)]
enum PreparedStrategyKind {
    Uniform {
        n_draw: usize,
        n_struct: usize,
        n_est: usize,
        p_1: usize,
        p_2: usize,
    },
    Clustered {
        n_clusters: usize,
        cluster_indptr: Vec<usize>,
        cluster_rows: Vec<u32>,
        c_draw: usize,
        c_struct: usize,
        c_est: usize,
        cp_1: usize,
        cp_2: usize,
        /// Per-group outer half-sample cluster IDs (`len == n_groups * half_c`) when paired.
        group_half_clusters: Vec<u32>,
        half_c: usize,
    },
    Stratified {
        n_strata: usize,
        strata_indptr: Vec<usize>,
        strata_rows: Vec<u32>,
        /// Target per-stratum draw counts (`len == n_strata`).
        draw_counts: Vec<usize>,
        /// Per-stratum structure counts (`len == n_strata`).
        struct_counts: Vec<usize>,
        /// Per-stratum estimation counts (`len == n_strata`; all 0 if `!honest`).
        est_counts: Vec<usize>,
        /// Per-stratum bootstrap candidate pool sizes (`len == n_strata`; empty if not honest bootstrap).
        p1_counts: Vec<usize>,
        p2_counts: Vec<usize>,
        /// Per-group per-stratum outer half-sample rows when paired:
        /// `group_strata_indptr[g * n_strata + s]..group_strata_indptr[g * n_strata + s + 1]`.
        group_strata_indptr: Vec<usize>,
        group_strata_rows: Vec<u32>,
    },
}

/// Pre-validated, immutable sampling context shared across all worker threads for a forest fit.
#[derive(Clone, Debug)]
pub(crate) struct PreparedSamplingContext {
    n_rows: usize,
    bootstrap: bool,
    honest: bool,
    paired_group_size: Option<usize>,
    max_struct_len: usize,
    max_est_len: usize,
    max_unit_count: usize,
    kind: PreparedStrategyKind,
    provenance: Option<TreeGroupProvenance>,
}

/// Reusable per-worker sampling scratch guaranteeing **zero heap allocations** inside per-tree
/// sampling loops.
#[derive(Clone, Debug)]
pub(crate) struct SamplingScratch {
    row_counts: Vec<u32>,
    unit_buf_a: Vec<u32>,
    unit_buf_b: Vec<u32>,
    unit_buf_c: Vec<u32>,
    unit_counts: Vec<u32>,
}

impl SamplingScratch {
    pub(crate) fn new(ctx: &PreparedSamplingContext) -> Self {
        let u = ctx.max_unit_count.max(1);
        Self {
            row_counts: vec![0u32; ctx.n_rows],
            unit_buf_a: vec![0u32; u],
            unit_buf_b: vec![0u32; u],
            unit_buf_c: vec![0u32; u],
            unit_counts: vec![0u32; u],
        }
    }
}

/// Outcome lengths written by [`PreparedSamplingContext::draw_tree_sample`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DrawnTreeSample {
    pub struct_len: usize,
    pub est_len: usize,
}

impl PreparedSamplingContext {
    /// Returns `true` when `SamplingStrategy::Uniform` and `paired_group_size.is_none()`,
    /// allowing legacy fast-paths to preserve exact `v0.1.3`/`v0.2` PRNG consumption.
    #[inline]
    pub(crate) fn is_default_uniform_unpaired(&self) -> bool {
        matches!(self.kind, PreparedStrategyKind::Uniform { .. })
            && self.paired_group_size.is_none()
    }

    #[inline]
    pub(crate) fn max_struct_len(&self) -> usize {
        self.max_struct_len
    }

    #[inline]
    pub(crate) fn max_est_len(&self) -> usize {
        self.max_est_len
    }

    #[inline]
    pub(crate) fn provenance(&self) -> Option<&TreeGroupProvenance> {
        self.provenance.as_ref()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_new(
        n_rows: usize,
        n_trees: u32,
        bootstrap: bool,
        max_samples: Option<SubsampleSpec>,
        honesty: Option<HonestConfig>,
        strategy: Option<&SamplingStrategy>,
        paired_group_size: Option<usize>,
        seed: u64,
    ) -> Result<Self> {
        if n_rows == 0 {
            return Err(ArborError::InvalidData {
                context: "sampling",
                reason: "n_rows must be >= 1, got 0".to_string(),
            });
        }
        if n_trees == 0 {
            return Err(ArborError::InvalidConfig {
                field: "n_trees",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        validate_paired_group_size(paired_group_size, n_trees)?;
        if let Some(ms) = max_samples {
            ms.validate()?;
        }
        if let Some(h) = honesty {
            h.validate()?;
        }

        let n_trees_usize = n_trees as usize;
        let strat = strategy.unwrap_or(&SamplingStrategy::Uniform);
        let master_rng = Xoshiro256PlusPlus::from_seed(seed);

        match strat {
            SamplingStrategy::Uniform => Self::prepare_uniform(
                n_rows,
                n_trees_usize,
                bootstrap,
                max_samples,
                honesty,
                paired_group_size,
                &master_rng,
            ),
            SamplingStrategy::Clustered { cluster_ids } => Self::prepare_clustered(
                n_rows,
                n_trees_usize,
                bootstrap,
                max_samples,
                honesty,
                cluster_ids,
                paired_group_size,
                &master_rng,
            ),
            SamplingStrategy::Stratified { strata } => Self::prepare_stratified(
                n_rows,
                n_trees_usize,
                bootstrap,
                max_samples,
                honesty,
                strata,
                paired_group_size,
                &master_rng,
            ),
        }
    }

    fn prepare_uniform(
        n_rows: usize,
        n_trees: usize,
        bootstrap: bool,
        max_samples: Option<SubsampleSpec>,
        honesty: Option<HonestConfig>,
        paired_group_size: Option<usize>,
        master_rng: &Xoshiro256PlusPlus,
    ) -> Result<Self> {
        if let Some(g) = paired_group_size {
            let half_n = n_rows / 2;
            if half_n == 0 {
                return Err(ArborError::InvalidData {
                    context: "paired_group_size",
                    reason: format!("paired half-sample requires n_rows >= 2, got {n_rows}"),
                });
            }
            let n_draw = match max_samples {
                Some(ms) => {
                    let resolved = ms.resolve(n_rows, false)?;
                    if !bootstrap && resolved > half_n {
                        return Err(ArborError::InvalidConfig {
                            field: "max_samples",
                            reason: format!(
                                "without-replacement max_samples ({resolved}) exceeds outer half-sample size ({half_n}) when paired_group_size is enabled"
                            ),
                        });
                    }
                    resolved
                }
                None => half_n,
            };
            let (n_struct, n_est, p_1, p_2) =
                resolve_honest_sizes(half_n, n_draw, bootstrap, honesty)?;

            let n_groups = n_trees / g;
            let mut tree_group_ids = Vec::with_capacity(n_trees);
            for t in 0..n_trees {
                tree_group_ids.push((t / g) as u32);
            }
            let mut indptr = Vec::with_capacity(n_groups + 1);
            indptr.push(0usize);
            let mut rows = vec![0u32; n_groups * half_n];
            for gid in 0..n_groups {
                let mut g_rng =
                    master_rng.fork_stream(GROUP_HALF_SAMPLE_STREAM_MASK ^ (gid as u64));
                let start = gid * half_n;
                knuth_select_indices(n_rows, half_n, &mut g_rng, &mut rows[start..start + half_n]);
                indptr.push(start + half_n);
            }

            let provenance = TreeGroupProvenance {
                n_trees,
                n_train_rows: n_rows,
                paired_group_size: g,
                n_groups,
                tree_group_ids,
                group_half_sample_indptr: indptr,
                group_half_sample_rows: rows,
            };

            Ok(Self {
                n_rows,
                bootstrap,
                honest: honesty.is_some(),
                paired_group_size: Some(g),
                max_struct_len: n_struct,
                max_est_len: n_est,
                max_unit_count: n_rows,
                kind: PreparedStrategyKind::Uniform {
                    n_draw,
                    n_struct,
                    n_est,
                    p_1,
                    p_2,
                },
                provenance: Some(provenance),
            })
        } else {
            let n_draw = match max_samples {
                Some(ms) => ms.resolve(n_rows, false)?,
                None => n_rows,
            };
            let (n_struct, n_est, p_1, p_2) =
                resolve_honest_sizes(n_rows, n_draw, bootstrap, honesty)?;
            Ok(Self {
                n_rows,
                bootstrap,
                honest: honesty.is_some(),
                paired_group_size: None,
                max_struct_len: n_struct,
                max_est_len: n_est,
                max_unit_count: n_rows,
                kind: PreparedStrategyKind::Uniform {
                    n_draw,
                    n_struct,
                    n_est,
                    p_1,
                    p_2,
                },
                provenance: None,
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_clustered(
        n_rows: usize,
        n_trees: usize,
        bootstrap: bool,
        max_samples: Option<SubsampleSpec>,
        honesty: Option<HonestConfig>,
        cluster_ids: &[u32],
        paired_group_size: Option<usize>,
        master_rng: &Xoshiro256PlusPlus,
    ) -> Result<Self> {
        const CTX: &str = "SamplingStrategy::Clustered";
        let (cluster_indptr, cluster_rows, cluster_sizes) =
            canonicalize_groups(cluster_ids, n_rows, CTX)?;
        let n_clusters = cluster_sizes.len();
        if n_clusters < 2 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "clustered sampling requires >= 2 distinct clusters, got {n_clusters}"
                ),
            });
        }

        let mut sorted_sizes = cluster_sizes.clone();
        sorted_sizes.sort_unstable_by(|a, b| b.cmp(a));
        let max_cluster_size = sorted_sizes[0];

        if let Some(g) = paired_group_size {
            let half_c = n_clusters / 2;
            let c_draw = match max_samples {
                Some(ms) => {
                    let resolved = ms.resolve(n_clusters, false)?;
                    if !bootstrap && resolved > half_c {
                        return Err(ArborError::InvalidConfig {
                            field: "max_samples",
                            reason: format!(
                                "without-replacement cluster draw ({resolved}) exceeds outer half-sample cluster count ({half_c}) when paired_group_size is enabled"
                            ),
                        });
                    }
                    resolved
                }
                None => half_c,
            };
            let (c_struct, c_est, cp_1, cp_2) =
                resolve_honest_sizes(half_c, c_draw, bootstrap, honesty).map_err(|_| {
                    ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "clustered paired half-sample with honesty requires >= 2 clusters per half-sample (got n_clusters={n_clusters}, half_c={half_c}, c_draw={c_draw})"
                        ),
                    }
                })?;

            let n_groups = n_trees / g;
            let mut tree_group_ids = Vec::with_capacity(n_trees);
            for t in 0..n_trees {
                tree_group_ids.push((t / g) as u32);
            }
            let mut group_half_clusters = vec![0u32; n_groups * half_c];
            let mut prov_indptr = Vec::with_capacity(n_groups + 1);
            prov_indptr.push(0usize);
            let mut prov_rows = Vec::new();
            let mut row_buf = Vec::new();

            for gid in 0..n_groups {
                let mut g_rng =
                    master_rng.fork_stream(GROUP_HALF_SAMPLE_STREAM_MASK ^ (gid as u64));
                let c_start = gid * half_c;
                knuth_select_indices(
                    n_clusters,
                    half_c,
                    &mut g_rng,
                    &mut group_half_clusters[c_start..c_start + half_c],
                );
                row_buf.clear();
                for &cid in &group_half_clusters[c_start..c_start + half_c] {
                    let c = cid as usize;
                    row_buf
                        .extend_from_slice(&cluster_rows[cluster_indptr[c]..cluster_indptr[c + 1]]);
                }
                row_buf.sort_unstable();
                prov_rows.extend_from_slice(&row_buf);
                prov_indptr.push(prov_rows.len());
            }

            let max_struct_len = if bootstrap {
                c_struct
                    .checked_mul(max_cluster_size)
                    .ok_or_else(|| ArborError::InvalidData {
                        context: CTX,
                        reason: "clustered bootstrap structure capacity overflow".to_string(),
                    })?
            } else {
                sorted_sizes.iter().take(c_struct).sum()
            };
            let max_est_len = if honesty.is_some() {
                if bootstrap {
                    c_est
                        .checked_mul(max_cluster_size)
                        .ok_or_else(|| ArborError::InvalidData {
                            context: CTX,
                            reason: "clustered bootstrap estimation capacity overflow".to_string(),
                        })?
                } else {
                    sorted_sizes.iter().take(c_est).sum()
                }
            } else {
                0
            };

            let provenance = TreeGroupProvenance {
                n_trees,
                n_train_rows: n_rows,
                paired_group_size: g,
                n_groups,
                tree_group_ids,
                group_half_sample_indptr: prov_indptr,
                group_half_sample_rows: prov_rows,
            };

            Ok(Self {
                n_rows,
                bootstrap,
                honest: honesty.is_some(),
                paired_group_size: Some(g),
                max_struct_len: max_struct_len.max(1),
                max_est_len,
                max_unit_count: n_clusters,
                kind: PreparedStrategyKind::Clustered {
                    n_clusters,
                    cluster_indptr,
                    cluster_rows,
                    c_draw,
                    c_struct,
                    c_est,
                    cp_1,
                    cp_2,
                    group_half_clusters,
                    half_c,
                },
                provenance: Some(provenance),
            })
        } else {
            let c_draw = match max_samples {
                Some(ms) => ms.resolve(n_clusters, false)?,
                None => n_clusters,
            };
            let (c_struct, c_est, cp_1, cp_2) =
                resolve_honest_sizes(n_clusters, c_draw, bootstrap, honesty).map_err(|_| {
                    ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "clustered honest splitting requires >= 1 cluster in both I_1 and I_2 (got n_clusters={n_clusters}, c_draw={c_draw})"
                        ),
                    }
                })?;

            let max_struct_len = if bootstrap {
                c_struct
                    .checked_mul(max_cluster_size)
                    .ok_or_else(|| ArborError::InvalidData {
                        context: CTX,
                        reason: "clustered bootstrap structure capacity overflow".to_string(),
                    })?
            } else {
                sorted_sizes.iter().take(c_struct).sum()
            };
            let max_est_len = if honesty.is_some() {
                if bootstrap {
                    c_est
                        .checked_mul(max_cluster_size)
                        .ok_or_else(|| ArborError::InvalidData {
                            context: CTX,
                            reason: "clustered bootstrap estimation capacity overflow".to_string(),
                        })?
                } else {
                    sorted_sizes.iter().take(c_est).sum()
                }
            } else {
                0
            };

            Ok(Self {
                n_rows,
                bootstrap,
                honest: honesty.is_some(),
                paired_group_size: None,
                max_struct_len: max_struct_len.max(1),
                max_est_len,
                max_unit_count: n_clusters,
                kind: PreparedStrategyKind::Clustered {
                    n_clusters,
                    cluster_indptr,
                    cluster_rows,
                    c_draw,
                    c_struct,
                    c_est,
                    cp_1,
                    cp_2,
                    group_half_clusters: Vec::new(),
                    half_c: 0,
                },
                provenance: None,
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_stratified(
        n_rows: usize,
        n_trees: usize,
        bootstrap: bool,
        max_samples: Option<SubsampleSpec>,
        honesty: Option<HonestConfig>,
        strata: &[u32],
        paired_group_size: Option<usize>,
        master_rng: &Xoshiro256PlusPlus,
    ) -> Result<Self> {
        const CTX: &str = "SamplingStrategy::Stratified";
        let (strata_indptr, strata_rows, strata_sizes) = canonicalize_groups(strata, n_rows, CTX)?;
        let n_strata = strata_sizes.len();
        if n_strata < 2 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "stratified sampling requires >= 2 distinct strata, got {n_strata}"
                ),
            });
        }
        let max_stratum_size = strata_sizes.iter().copied().max().unwrap_or(1);

        let (pool_sizes, provenance, group_strata_indptr, group_strata_rows) = if let Some(g) =
            paired_group_size
        {
            let min_half_per_stratum = if honesty.is_some() { 2 } else { 1 };
            for (s, &sz) in strata_sizes.iter().enumerate() {
                let min_pop = min_half_per_stratum * 2;
                if sz < min_pop {
                    return Err(ArborError::InvalidData {
                        context: CTX,
                        reason: format!(
                            "stratum {s} has size {sz} < required minimum {min_pop} for paired half-sample sampling"
                        ),
                    });
                }
            }
            let total_half = n_rows / 2;
            let half_counts =
                apportion_proportional(&strata_sizes, total_half, min_half_per_stratum, true, CTX)?;
            let n_groups = n_trees / g;
            let mut tree_group_ids = Vec::with_capacity(n_trees);
            for t in 0..n_trees {
                tree_group_ids.push((t / g) as u32);
            }

            let mut gs_indptr = Vec::with_capacity(n_groups * n_strata + 1);
            gs_indptr.push(0usize);
            let mut gs_rows = Vec::with_capacity(n_groups * total_half);
            let mut prov_indptr = Vec::with_capacity(n_groups + 1);
            prov_indptr.push(0usize);
            let mut prov_rows = Vec::with_capacity(n_groups * total_half);
            let mut tmp_stratum = vec![0u32; max_stratum_size];
            let mut tmp_group = Vec::with_capacity(total_half);

            for gid in 0..n_groups {
                let mut g_rng =
                    master_rng.fork_stream(GROUP_HALF_SAMPLE_STREAM_MASK ^ (gid as u64));
                tmp_group.clear();
                for s in 0..n_strata {
                    let src = &strata_rows[strata_indptr[s]..strata_indptr[s + 1]];
                    let h_s = half_counts[s];
                    knuth_select_from_slice(src, h_s, &mut g_rng, &mut tmp_stratum[..h_s]);
                    gs_rows.extend_from_slice(&tmp_stratum[..h_s]);
                    gs_indptr.push(gs_rows.len());
                    tmp_group.extend_from_slice(&tmp_stratum[..h_s]);
                }
                tmp_group.sort_unstable();
                prov_rows.extend_from_slice(&tmp_group);
                prov_indptr.push(prov_rows.len());
            }

            let prov = TreeGroupProvenance {
                n_trees,
                n_train_rows: n_rows,
                paired_group_size: g,
                n_groups,
                tree_group_ids,
                group_half_sample_indptr: prov_indptr,
                group_half_sample_rows: prov_rows,
            };
            (half_counts, Some(prov), gs_indptr, gs_rows)
        } else {
            (strata_sizes.clone(), None, Vec::new(), Vec::new())
        };

        let pool_total: usize = pool_sizes.iter().sum();
        let n_draw = match max_samples {
            Some(ms) => {
                let resolved = ms.resolve(n_rows, false)?;
                if !bootstrap && resolved > pool_total {
                    return Err(ArborError::InvalidConfig {
                        field: "max_samples",
                        reason: format!(
                            "without-replacement max_samples ({resolved}) exceeds available pool size ({pool_total})"
                        ),
                    });
                }
                resolved
            }
            None => pool_total,
        };

        let min_draw_per_stratum = if honesty.is_some() { 2 } else { 1 };
        let draw_counts =
            apportion_proportional(&pool_sizes, n_draw, min_draw_per_stratum, !bootstrap, CTX)?;

        let mut struct_counts = Vec::with_capacity(n_strata);
        let mut est_counts = Vec::with_capacity(n_strata);
        let mut p1_counts = Vec::new();
        let mut p2_counts = Vec::new();

        if let Some(h) = honesty {
            if bootstrap {
                p1_counts.reserve(n_strata);
                p2_counts.reserve(n_strata);
            }
            for s in 0..n_strata {
                let d_s = draw_counts[s];
                let pop_s = pool_sizes[s];
                let (ns, ne, p1, p2) =
                    resolve_honest_sizes(pop_s, d_s, bootstrap, Some(h)).map_err(|_| {
                        ArborError::InvalidData {
                            context: CTX,
                            reason: format!(
                                "stratum {s} (pool_size={pop_s}, draw={d_s}) cannot be split honestly into non-empty I_1 and I_2"
                            ),
                        }
                    })?;
                struct_counts.push(ns);
                est_counts.push(ne);
                if bootstrap {
                    p1_counts.push(p1);
                    p2_counts.push(p2);
                }
            }
        } else {
            struct_counts.clone_from(&draw_counts);
            est_counts.resize(n_strata, 0);
        }

        let max_struct_len: usize = struct_counts.iter().sum();
        let max_est_len: usize = est_counts.iter().sum();

        Ok(Self {
            n_rows,
            bootstrap,
            honest: honesty.is_some(),
            paired_group_size,
            max_struct_len: max_struct_len.max(1),
            max_est_len,
            max_unit_count: max_stratum_size.max(n_strata),
            kind: PreparedStrategyKind::Stratified {
                n_strata,
                strata_indptr,
                strata_rows,
                draw_counts,
                struct_counts,
                est_counts,
                p1_counts,
                p2_counts,
                group_strata_indptr,
                group_strata_rows,
            },
            provenance,
        })
    }

    /// Draws tree `tree_idx`'s structure (and optional honest estimation) rows in monotone
    /// non-decreasing row ID order with **zero heap allocations**.
    ///
    /// Also sets bits in `in_bag_tmp` (when `mark_in_bag == true`) for every row appearing in
    /// either `active_out` or `est_out`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draw_tree_sample(
        &self,
        tree_idx: usize,
        tree_rng: &mut Xoshiro256PlusPlus,
        scratch: &mut SamplingScratch,
        active_out: &mut [u32],
        est_out: &mut [u32],
        in_bag_tmp: &mut [u64],
        mark_in_bag: bool,
    ) -> DrawnTreeSample {
        if mark_in_bag {
            in_bag_tmp.fill(0);
        }
        match &self.kind {
            PreparedStrategyKind::Uniform {
                n_draw,
                n_struct,
                n_est,
                p_1,
                p_2,
            } => self.draw_uniform(
                tree_idx,
                *n_draw,
                *n_struct,
                *n_est,
                *p_1,
                *p_2,
                tree_rng,
                scratch,
                active_out,
                est_out,
                in_bag_tmp,
                mark_in_bag,
            ),
            PreparedStrategyKind::Clustered {
                n_clusters,
                cluster_indptr,
                cluster_rows,
                c_draw,
                c_struct,
                c_est,
                cp_1,
                cp_2,
                group_half_clusters,
                half_c,
            } => self.draw_clustered(
                tree_idx,
                *n_clusters,
                cluster_indptr,
                cluster_rows,
                *c_draw,
                *c_struct,
                *c_est,
                *cp_1,
                *cp_2,
                group_half_clusters,
                *half_c,
                tree_rng,
                scratch,
                active_out,
                est_out,
                in_bag_tmp,
                mark_in_bag,
            ),
            PreparedStrategyKind::Stratified {
                n_strata,
                strata_indptr,
                strata_rows,
                draw_counts,
                struct_counts,
                est_counts,
                p1_counts,
                p2_counts,
                group_strata_indptr,
                group_strata_rows,
            } => self.draw_stratified(
                tree_idx,
                *n_strata,
                strata_indptr,
                strata_rows,
                draw_counts,
                struct_counts,
                est_counts,
                p1_counts,
                p2_counts,
                group_strata_indptr,
                group_strata_rows,
                tree_rng,
                scratch,
                active_out,
                est_out,
                in_bag_tmp,
                mark_in_bag,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_uniform(
        &self,
        tree_idx: usize,
        n_draw: usize,
        n_struct: usize,
        n_est: usize,
        p_1: usize,
        p_2: usize,
        tree_rng: &mut Xoshiro256PlusPlus,
        scratch: &mut SamplingScratch,
        active_out: &mut [u32],
        est_out: &mut [u32],
        in_bag_tmp: &mut [u64],
        mark_in_bag: bool,
    ) -> DrawnTreeSample {
        // Source candidate pool: either the paired group's outer half-sample or `0..n_rows`.
        let half_opt: Option<&[u32]> = self.provenance.as_ref().map(|prov| {
            let gid = prov.tree_group_ids[tree_idx] as usize;
            let s = prov.group_half_sample_indptr[gid];
            let e = prov.group_half_sample_indptr[gid + 1];
            &prov.group_half_sample_rows[s..e]
        });

        let pool_len = half_opt.map_or(self.n_rows, <[u32]>::len);

        if !self.honest {
            if self.bootstrap {
                scratch.row_counts[..self.n_rows].fill(0);
                if let Some(half) = half_opt {
                    for _ in 0..n_draw {
                        let r = half[tree_rng.next_usize_below(pool_len)] as usize;
                        scratch.row_counts[r] += 1;
                    }
                } else {
                    for _ in 0..n_draw {
                        let r = tree_rng.next_usize_below(self.n_rows);
                        scratch.row_counts[r] += 1;
                    }
                }
                let len = expand_counts_to_sorted(
                    &scratch.row_counts[..self.n_rows],
                    active_out,
                    in_bag_tmp,
                    mark_in_bag,
                );
                return DrawnTreeSample {
                    struct_len: len,
                    est_len: 0,
                };
            }
            if let Some(half) = half_opt {
                if n_draw == pool_len {
                    active_out[..n_draw].copy_from_slice(half);
                } else {
                    knuth_select_from_slice(half, n_draw, tree_rng, &mut active_out[..n_draw]);
                }
                if mark_in_bag {
                    for &row in &active_out[..n_draw] {
                        let r = row as usize;
                        in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
                    }
                }
                return DrawnTreeSample {
                    struct_len: n_draw,
                    est_len: 0,
                };
            }
            if n_draw < self.n_rows {
                knuth_select_indices(self.n_rows, n_draw, tree_rng, &mut active_out[..n_draw]);
            } else {
                for (r, dst) in active_out.iter_mut().enumerate().take(self.n_rows) {
                    *dst = r as u32;
                }
            }
            if mark_in_bag {
                for &row in &active_out[..n_draw] {
                    let r = row as usize;
                    in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
                }
            }
            return DrawnTreeSample {
                struct_len: n_draw,
                est_len: 0,
            };
        }

        // Honest mode: disjoint I_1 and I_2.
        if !self.bootstrap {
            if let Some(half) = half_opt {
                if n_draw == pool_len {
                    knuth_partition_slice(
                        half,
                        n_struct,
                        tree_rng,
                        &mut active_out[..n_struct],
                        &mut est_out[..n_est],
                    );
                } else {
                    knuth_select_from_slice(
                        half,
                        n_draw,
                        tree_rng,
                        &mut scratch.unit_buf_a[..n_draw],
                    );
                    knuth_partition_slice(
                        &scratch.unit_buf_a[..n_draw],
                        n_struct,
                        tree_rng,
                        &mut active_out[..n_struct],
                        &mut est_out[..n_est],
                    );
                }
            } else {
                if n_draw == self.n_rows {
                    for (r, dst) in scratch.unit_buf_a.iter_mut().enumerate().take(self.n_rows) {
                        *dst = r as u32;
                    }
                } else {
                    knuth_select_indices(
                        self.n_rows,
                        n_draw,
                        tree_rng,
                        &mut scratch.unit_buf_a[..n_draw],
                    );
                }
                knuth_partition_slice(
                    &scratch.unit_buf_a[..n_draw],
                    n_struct,
                    tree_rng,
                    &mut active_out[..n_struct],
                    &mut est_out[..n_est],
                );
            }
            if mark_in_bag {
                for &row in &active_out[..n_struct] {
                    let r = row as usize;
                    in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
                }
                for &row in &est_out[..n_est] {
                    let r = row as usize;
                    in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
                }
            }
            DrawnTreeSample {
                struct_len: n_struct,
                est_len: n_est,
            }
        } else {
            // Honest bootstrap: partition candidate pool into disjoint P_1 (size p_1) and P_2 (size p_2).
            if let Some(half) = half_opt {
                knuth_partition_slice(
                    half,
                    p_1,
                    tree_rng,
                    &mut scratch.unit_buf_a[..p_1],
                    &mut scratch.unit_buf_b[..p_2],
                );
            } else {
                let mut pos1 = 0usize;
                let mut pos2 = 0usize;
                for r in 0..self.n_rows {
                    let need1 = p_1 - pos1;
                    let rem = self.n_rows - r;
                    if need1 > 0 && tree_rng.next_usize_below(rem) < need1 {
                        scratch.unit_buf_a[pos1] = r as u32;
                        pos1 += 1;
                    } else {
                        scratch.unit_buf_b[pos2] = r as u32;
                        pos2 += 1;
                    }
                }
            }
            scratch.row_counts[..self.n_rows].fill(0);
            for _ in 0..n_struct {
                let r = scratch.unit_buf_a[tree_rng.next_usize_below(p_1)] as usize;
                scratch.row_counts[r] += 1;
            }
            for _ in 0..n_est {
                let r = scratch.unit_buf_b[tree_rng.next_usize_below(p_2)] as usize;
                scratch.row_counts[r] += 1;
            }
            let out1 = expand_pool_counts(
                &scratch.unit_buf_a[..p_1],
                &scratch.row_counts,
                active_out,
                in_bag_tmp,
                mark_in_bag,
            );
            let out2 = expand_pool_counts(
                &scratch.unit_buf_b[..p_2],
                &scratch.row_counts,
                est_out,
                in_bag_tmp,
                mark_in_bag,
            );
            DrawnTreeSample {
                struct_len: out1,
                est_len: out2,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_clustered(
        &self,
        tree_idx: usize,
        n_clusters: usize,
        cluster_indptr: &[usize],
        cluster_rows: &[u32],
        c_draw: usize,
        c_struct: usize,
        c_est: usize,
        cp_1: usize,
        cp_2: usize,
        group_half_clusters: &[u32],
        half_c: usize,
        tree_rng: &mut Xoshiro256PlusPlus,
        scratch: &mut SamplingScratch,
        active_out: &mut [u32],
        est_out: &mut [u32],
        in_bag_tmp: &mut [u64],
        mark_in_bag: bool,
    ) -> DrawnTreeSample {
        // Candidate cluster pool for this tree.
        let half_clusters_opt: Option<&[u32]> = self.paired_group_size.map(|g| {
            let gid = tree_idx / g;
            let start = gid * half_c;
            &group_half_clusters[start..start + half_c]
        });

        if !self.honest {
            scratch.unit_counts[..n_clusters].fill(0);
            if self.bootstrap {
                if let Some(hc) = half_clusters_opt {
                    for _ in 0..c_draw {
                        let cid = hc[tree_rng.next_usize_below(hc.len())] as usize;
                        scratch.unit_counts[cid] += 1;
                    }
                } else {
                    for _ in 0..c_draw {
                        let cid = tree_rng.next_usize_below(n_clusters);
                        scratch.unit_counts[cid] += 1;
                    }
                }
            } else if let Some(hc) = half_clusters_opt {
                if c_draw == hc.len() {
                    for &cid in hc {
                        scratch.unit_counts[cid as usize] = 1;
                    }
                } else {
                    knuth_select_from_slice(
                        hc,
                        c_draw,
                        tree_rng,
                        &mut scratch.unit_buf_a[..c_draw],
                    );
                    for &cid in &scratch.unit_buf_a[..c_draw] {
                        scratch.unit_counts[cid as usize] = 1;
                    }
                }
            } else if c_draw == n_clusters {
                scratch.unit_counts[..n_clusters].fill(1);
            } else {
                knuth_select_indices(
                    n_clusters,
                    c_draw,
                    tree_rng,
                    &mut scratch.unit_buf_a[..c_draw],
                );
                for &cid in &scratch.unit_buf_a[..c_draw] {
                    scratch.unit_counts[cid as usize] = 1;
                }
            }

            let struct_len = expand_cluster_counts_to_sorted_rows(
                &scratch.unit_counts[..n_clusters],
                cluster_indptr,
                cluster_rows,
                &mut scratch.row_counts[..self.n_rows],
                active_out,
                in_bag_tmp,
                mark_in_bag,
            );
            return DrawnTreeSample {
                struct_len,
                est_len: 0,
            };
        }

        // Honest clustered mode: whole clusters are partitioned into strictly disjoint C_1 and C_2.
        if !self.bootstrap {
            if let Some(hc) = half_clusters_opt {
                if c_draw == hc.len() {
                    knuth_partition_slice(
                        hc,
                        c_struct,
                        tree_rng,
                        &mut scratch.unit_buf_b[..c_struct],
                        &mut scratch.unit_buf_c[..c_est],
                    );
                } else {
                    knuth_select_from_slice(
                        hc,
                        c_draw,
                        tree_rng,
                        &mut scratch.unit_buf_a[..c_draw],
                    );
                    knuth_partition_slice(
                        &scratch.unit_buf_a[..c_draw],
                        c_struct,
                        tree_rng,
                        &mut scratch.unit_buf_b[..c_struct],
                        &mut scratch.unit_buf_c[..c_est],
                    );
                }
            } else {
                if c_draw == n_clusters {
                    for (c, dst) in scratch.unit_buf_a.iter_mut().enumerate().take(n_clusters) {
                        *dst = c as u32;
                    }
                } else {
                    knuth_select_indices(
                        n_clusters,
                        c_draw,
                        tree_rng,
                        &mut scratch.unit_buf_a[..c_draw],
                    );
                }
                knuth_partition_slice(
                    &scratch.unit_buf_a[..c_draw],
                    c_struct,
                    tree_rng,
                    &mut scratch.unit_buf_b[..c_struct],
                    &mut scratch.unit_buf_c[..c_est],
                );
            }

            // Expand C_1 -> active_out (monotone sorted).
            scratch.unit_counts[..n_clusters].fill(0);
            for &cid in &scratch.unit_buf_b[..c_struct] {
                scratch.unit_counts[cid as usize] = 1;
            }
            let struct_len = expand_cluster_counts_to_sorted_rows(
                &scratch.unit_counts[..n_clusters],
                cluster_indptr,
                cluster_rows,
                &mut scratch.row_counts[..self.n_rows],
                active_out,
                in_bag_tmp,
                mark_in_bag,
            );

            // Expand C_2 -> est_out (monotone sorted, guaranteed disjoint cluster IDs).
            scratch.unit_counts[..n_clusters].fill(0);
            for &cid in &scratch.unit_buf_c[..c_est] {
                scratch.unit_counts[cid as usize] = 1;
            }
            let est_len = expand_cluster_counts_to_sorted_rows(
                &scratch.unit_counts[..n_clusters],
                cluster_indptr,
                cluster_rows,
                &mut scratch.row_counts[..self.n_rows],
                est_out,
                in_bag_tmp,
                mark_in_bag,
            );

            DrawnTreeSample {
                struct_len,
                est_len,
            }
        } else {
            // Honest clustered bootstrap: partition candidate cluster pool into disjoint P_1 and P_2.
            if let Some(hc) = half_clusters_opt {
                knuth_partition_slice(
                    hc,
                    cp_1,
                    tree_rng,
                    &mut scratch.unit_buf_b[..cp_1],
                    &mut scratch.unit_buf_c[..cp_2],
                );
            } else {
                for (c, dst) in scratch.unit_buf_a.iter_mut().enumerate().take(n_clusters) {
                    *dst = c as u32;
                }
                knuth_partition_slice(
                    &scratch.unit_buf_a[..n_clusters],
                    cp_1,
                    tree_rng,
                    &mut scratch.unit_buf_b[..cp_1],
                    &mut scratch.unit_buf_c[..cp_2],
                );
            }

            // Sample c_struct clusters with replacement from P_1.
            scratch.unit_counts[..n_clusters].fill(0);
            for _ in 0..c_struct {
                let cid = scratch.unit_buf_b[tree_rng.next_usize_below(cp_1)] as usize;
                scratch.unit_counts[cid] += 1;
            }
            let struct_len = expand_cluster_counts_to_sorted_rows(
                &scratch.unit_counts[..n_clusters],
                cluster_indptr,
                cluster_rows,
                &mut scratch.row_counts[..self.n_rows],
                active_out,
                in_bag_tmp,
                mark_in_bag,
            );

            // Sample c_est clusters with replacement from P_2 (disjoint from P_1!).
            scratch.unit_counts[..n_clusters].fill(0);
            for _ in 0..c_est {
                let cid = scratch.unit_buf_c[tree_rng.next_usize_below(cp_2)] as usize;
                scratch.unit_counts[cid] += 1;
            }
            let est_len = expand_cluster_counts_to_sorted_rows(
                &scratch.unit_counts[..n_clusters],
                cluster_indptr,
                cluster_rows,
                &mut scratch.row_counts[..self.n_rows],
                est_out,
                in_bag_tmp,
                mark_in_bag,
            );

            DrawnTreeSample {
                struct_len,
                est_len,
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_stratified(
        &self,
        tree_idx: usize,
        n_strata: usize,
        strata_indptr: &[usize],
        strata_rows: &[u32],
        draw_counts: &[usize],
        struct_counts: &[usize],
        est_counts: &[usize],
        p1_counts: &[usize],
        p2_counts: &[usize],
        group_strata_indptr: &[usize],
        group_strata_rows: &[u32],
        tree_rng: &mut Xoshiro256PlusPlus,
        scratch: &mut SamplingScratch,
        active_out: &mut [u32],
        est_out: &mut [u32],
        in_bag_tmp: &mut [u64],
        mark_in_bag: bool,
    ) -> DrawnTreeSample {
        let gid_opt = self.paired_group_size.map(|g| tree_idx / g);

        let stratum_pool = |s: usize| -> &[u32] {
            if let Some(gid) = gid_opt {
                let slot = gid * n_strata + s;
                &group_strata_rows[group_strata_indptr[slot]..group_strata_indptr[slot + 1]]
            } else {
                &strata_rows[strata_indptr[s]..strata_indptr[s + 1]]
            }
        };

        if !self.honest {
            scratch.row_counts[..self.n_rows].fill(0);
            for (s, &d_s) in draw_counts.iter().enumerate().take(n_strata) {
                let pool_s = stratum_pool(s);
                if self.bootstrap {
                    for _ in 0..d_s {
                        let r = pool_s[tree_rng.next_usize_below(pool_s.len())] as usize;
                        scratch.row_counts[r] += 1;
                    }
                } else if d_s == pool_s.len() {
                    for &r in pool_s {
                        scratch.row_counts[r as usize] = 1;
                    }
                } else {
                    knuth_select_from_slice(pool_s, d_s, tree_rng, &mut scratch.unit_buf_a[..d_s]);
                    for &r in &scratch.unit_buf_a[..d_s] {
                        scratch.row_counts[r as usize] = 1;
                    }
                }
            }
            let struct_len = expand_counts_to_sorted(
                &scratch.row_counts[..self.n_rows],
                active_out,
                in_bag_tmp,
                mark_in_bag,
            );
            return DrawnTreeSample {
                struct_len,
                est_len: 0,
            };
        }

        // Honest stratified mode: split every stratum into disjoint I_{1,s} and I_{2,s}.
        // First collect I_1 row counts, emit `active_out`, then collect I_2 row counts?
        // Wait: to keep PRNG order simple per stratum without extra row_counts array, we mark
        // I_1 counts in `row_counts` and temporarily store I_2 counts encoded in upper 16 bits
        // (`(c2 << 16) | c1`) — supports up to 65,535 bootstrap multiplicities per row!
        // For extreme multiplicities >= 65535 (impossible in practice unless n_draw >= 65535 on 1 row),
        // we can do a clean 2-pass using `row_counts` for I_1 and `est_out` via counting only when
        // needed; even simpler: accumulate `c1` into `row_counts` and emit `I_2` into `est_out`
        // directly, then sort `est_out`? No, sorting is O(m log m); encoding `c1` in `row_counts`
        // and collecting `est_out` via a single radix-free pass with `row_counts` is O(N)!
        // Let's check: can `est_out` hold `I_2` counts before we sort? Even simpler:
        // `row_counts` is `Vec<u32>` of len `n_rows`, and we only touch each stratum's disjoint
        // rows! Within each stratum, rows in `I_1` and `I_2` are STRICTLY DISJOINT (`I_1 ∩ I_2 = ∅`)!
        // So `row_counts[r]` is NEVER incremented by BOTH `I_1` and `I_2`!
        // We just tag `I_2` entries with the high bit `0x8000_0000` (capacity 2^31 - 1 multiplicities)!
        const EST_BIT: u32 = 0x8000_0000;
        const CNT_MASK: u32 = 0x7FFF_FFFF;

        scratch.row_counts[..self.n_rows].fill(0);
        for s in 0..n_strata {
            let pool_s = stratum_pool(s);
            let ns = struct_counts[s];
            let ne = est_counts[s];
            if !self.bootstrap {
                let d_s = draw_counts[s];
                if d_s == pool_s.len() {
                    knuth_partition_slice(
                        pool_s,
                        ns,
                        tree_rng,
                        &mut scratch.unit_buf_b[..ns],
                        &mut scratch.unit_buf_c[..ne],
                    );
                } else {
                    knuth_select_from_slice(pool_s, d_s, tree_rng, &mut scratch.unit_buf_a[..d_s]);
                    knuth_partition_slice(
                        &scratch.unit_buf_a[..d_s],
                        ns,
                        tree_rng,
                        &mut scratch.unit_buf_b[..ns],
                        &mut scratch.unit_buf_c[..ne],
                    );
                }
                for &r in &scratch.unit_buf_b[..ns] {
                    scratch.row_counts[r as usize] = 1;
                }
                for &r in &scratch.unit_buf_c[..ne] {
                    scratch.row_counts[r as usize] = EST_BIT | 1;
                }
            } else {
                let p1 = p1_counts[s];
                let p2 = p2_counts[s];
                knuth_partition_slice(
                    pool_s,
                    p1,
                    tree_rng,
                    &mut scratch.unit_buf_b[..p1],
                    &mut scratch.unit_buf_c[..p2],
                );
                for _ in 0..ns {
                    let r = scratch.unit_buf_b[tree_rng.next_usize_below(p1)] as usize;
                    scratch.row_counts[r] += 1;
                }
                for _ in 0..ne {
                    let r = scratch.unit_buf_c[tree_rng.next_usize_below(p2)] as usize;
                    let cur = scratch.row_counts[r] & CNT_MASK;
                    scratch.row_counts[r] = EST_BIT | (cur + 1);
                }
            }
        }

        let mut pos1 = 0usize;
        let mut pos2 = 0usize;
        for (r, &tagged) in scratch.row_counts[..self.n_rows].iter().enumerate() {
            if tagged == 0 {
                continue;
            }
            if mark_in_bag {
                in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
            }
            let cnt = tagged & CNT_MASK;
            if (tagged & EST_BIT) == 0 {
                for _ in 0..cnt {
                    active_out[pos1] = r as u32;
                    pos1 += 1;
                }
            } else {
                for _ in 0..cnt {
                    est_out[pos2] = r as u32;
                    pos2 += 1;
                }
            }
        }

        DrawnTreeSample {
            struct_len: pos1,
            est_len: pos2,
        }
    }
}

#[inline]
fn expand_counts_to_sorted(
    row_counts: &[u32],
    out: &mut [u32],
    in_bag_tmp: &mut [u64],
    mark_in_bag: bool,
) -> usize {
    let mut pos = 0usize;
    for (r, &cnt) in row_counts.iter().enumerate() {
        if cnt > 0 {
            if mark_in_bag {
                in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
            }
            for _ in 0..cnt {
                out[pos] = r as u32;
                pos += 1;
            }
        }
    }
    pos
}

#[inline]
fn expand_pool_counts(
    pool_rows: &[u32],
    row_counts: &[u32],
    out: &mut [u32],
    in_bag_tmp: &mut [u64],
    mark_in_bag: bool,
) -> usize {
    let mut pos = 0usize;
    for &row in pool_rows {
        let cnt = row_counts[row as usize];
        if cnt > 0 {
            if mark_in_bag {
                let r = row as usize;
                in_bag_tmp[r >> 6] |= 1u64 << (r & 63);
            }
            for _ in 0..cnt {
                out[pos] = row;
                pos += 1;
            }
        }
    }
    pos
}

#[inline]
fn expand_cluster_counts_to_sorted_rows(
    cluster_counts: &[u32],
    cluster_indptr: &[usize],
    cluster_rows: &[u32],
    row_counts: &mut [u32],
    out: &mut [u32],
    in_bag_tmp: &mut [u64],
    mark_in_bag: bool,
) -> usize {
    row_counts.fill(0);
    for (c, &mult) in cluster_counts.iter().enumerate() {
        if mult > 0 {
            for &r in &cluster_rows[cluster_indptr[c]..cluster_indptr[c + 1]] {
                row_counts[r as usize] += mult;
            }
        }
    }
    expand_counts_to_sorted(row_counts, out, in_bag_tmp, mark_in_bag)
}

/// Materialized deterministic per-tree sample plan usable directly with custom forest builders
/// ([`ExactCustomForestBuilder`](crate::ExactCustomForestBuilder) and
/// [`HistogramCustomForestBuilder`](crate::HistogramCustomForestBuilder)).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeSamplePlan {
    n_trees: usize,
    n_rows: usize,
    honest: bool,
    struct_indptr: Vec<usize>,
    struct_rows: Vec<u32>,
    est_indptr: Vec<usize>,
    est_rows: Vec<u32>,
    provenance: Option<TreeGroupProvenance>,
}

impl TreeSamplePlan {
    /// Generates a deterministic per-tree sampling plan under any [`SamplingStrategy`],
    /// optional [`HonestConfig`], and optional `paired_group_size`.
    ///
    /// # Errors
    /// Returns [`ArborError`] if any strategy, shape, or subsample invariant is violated.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        n_rows: usize,
        n_trees: u32,
        bootstrap: bool,
        max_samples: Option<SubsampleSpec>,
        honesty: Option<HonestConfig>,
        strategy: &SamplingStrategy,
        paired_group_size: Option<usize>,
        seed: u64,
    ) -> Result<Self> {
        let ctx = PreparedSamplingContext::try_new(
            n_rows,
            n_trees,
            bootstrap,
            max_samples,
            honesty,
            Some(strategy),
            paired_group_size,
            seed,
        )?;
        let n_t = n_trees as usize;
        let master_rng = Xoshiro256PlusPlus::from_seed(seed);
        let mut scratch = SamplingScratch::new(&ctx);
        let mut active_buf = vec![0u32; ctx.max_struct_len().max(1)];
        let mut est_buf = vec![0u32; ctx.max_est_len().max(1)];

        let mut struct_indptr = Vec::with_capacity(n_t + 1);
        struct_indptr.push(0usize);
        let mut struct_rows = Vec::new();
        let mut est_indptr = Vec::with_capacity(n_t + 1);
        est_indptr.push(0usize);
        let mut est_rows = Vec::new();

        for t in 0..n_t {
            let mut tree_rng = master_rng.fork_stream(t as u64);
            let drawn = ctx.draw_tree_sample(
                t,
                &mut tree_rng,
                &mut scratch,
                &mut active_buf,
                &mut est_buf,
                &mut [],
                false,
            );
            struct_rows.extend_from_slice(&active_buf[..drawn.struct_len]);
            struct_indptr.push(struct_rows.len());
            if ctx.honest {
                est_rows.extend_from_slice(&est_buf[..drawn.est_len]);
            }
            est_indptr.push(est_rows.len());
        }

        Ok(Self {
            n_trees: n_t,
            n_rows,
            honest: ctx.honest,
            struct_indptr,
            struct_rows,
            est_indptr,
            est_rows,
            provenance: ctx.provenance,
        })
    }

    /// Number of trees in this sampling plan.
    #[inline]
    pub fn n_trees(&self) -> usize {
        self.n_trees
    }

    /// Number of training rows covered by this sampling plan.
    #[inline]
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Whether each tree split contains disjoint structure ($I_1$) and estimation ($I_2$) slices.
    #[inline]
    pub fn is_honest(&self) -> bool {
        self.honest
    }

    /// Returns the paired-group provenance when `paired_group_size` was enabled.
    #[inline]
    pub fn group_provenance(&self) -> Option<&TreeGroupProvenance> {
        self.provenance.as_ref()
    }

    /// Borrows all per-tree splits as [`TreeSampleSplit`] slices for custom forest builders.
    pub fn as_sample_splits(&self) -> Vec<TreeSampleSplit<'_>> {
        let mut out = Vec::with_capacity(self.n_trees);
        for t in 0..self.n_trees {
            let s_rows = &self.struct_rows[self.struct_indptr[t]..self.struct_indptr[t + 1]];
            if self.honest {
                let e_rows = &self.est_rows[self.est_indptr[t]..self.est_indptr[t + 1]];
                out.push(TreeSampleSplit::Honest {
                    structure_rows: s_rows,
                    estimation_rows: e_rows,
                });
            } else {
                out.push(TreeSampleSplit::InBag { rows: s_rows });
            }
        }
        out
    }
}
