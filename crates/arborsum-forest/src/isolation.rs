//! Continuous raw-float Isolation Forest (Liu, Ting & Zhou, ICDM 2008).
//!
//! Resolves `M7-Trap-FOR-06` from first principles:
//! - Operates directly on continuous `f64` values gathered from any [`RowBlockView`] into
//!   L1/L2-resident per-worker subsample buffers (zero 255-bin quantization artifacts that would
//!   collapse continuous outlier gaps!).
//! - Computes the exact average unsuccessful BST path length $c(n)$ in $O(1)$ time via an exact
//!   65-entry compile-time `HARMONIC_LUT` for $k \le 64$ and a 5-term Euler-Maclaurin expansion
//!   for $k > 64$ (smooth, strictly increasing, accurate to `< 1e-15` relative error for all
//!   $n \in [1, u32::\text{MAX}]$).
//! - Encodes leaf values as $v_{t, \ell} = (d_\ell + c(n_\ell)) / T$ inside validated [`FlatTree`]s
//!   so [`TreeEnsemble::predict_block_into`] computes exact mean path length $E[h(x)]$ using
//!   `arborsum-core`'s tiled `FlatArrayTree<6>` / 8-row ILP inference engine with `0` heap
//!   allocations and `0`-ULP `single == 1T == NT` parity, and unlocks `arborsum-shap`
//!   explanations on Isolation Forests natively!

use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use arborsum_core::{
    ArborError, ColMajorView, CsrView, FlatTree, LEAF_NODE_INDEX, PerThreadScratch, PostTransform,
    Result, RowBlockView, RowMajorView, ThreadPool, TreeEnsemble, TreeNode, TreeNodeStat,
    Xoshiro256PlusPlus, canonicalize_f64, validate_row_block_no_inf,
};

use crate::config::IsolationForestConfig;

/// Euler-Mascheroni constant $\gamma = \lim_{n \to \infty}(H_n - \ln n)$ rounded to exact `f64`.
const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;

/// Minimum `(rows * trees)` work units before convenience allocating methods spin up a
/// multi-threaded pool.
const CONVENIENCE_PARALLEL_PREDICT_WORK: usize = 8_192;

/// Compile-time exact harmonic number lookup table $H(k) = \sum_{j=1}^k \frac{1}{j}$ for
/// $0 \le k \le 64$ computed via Kahan compensated summation in `f64`.
const fn build_harmonic_lut() -> [f64; 65] {
    let mut lut = [0.0_f64; 65];
    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    let mut k = 1usize;
    while k <= 64 {
        let term = 1.0 / (k as f64);
        let y = term - comp;
        let t = sum + y;
        comp = (t - sum) - y;
        sum = t;
        lut[k] = sum;
        k += 1;
    }
    lut
}

const HARMONIC_LUT: [f64; 65] = build_harmonic_lut();

/// Computes the exact harmonic number $H(k) = \sum_{j=1}^k \frac{1}{j}$ in $O(1)$ time to
/// machine precision (`< 0.5` ULP across all $k \ge 1$).
#[inline]
fn harmonic_number(k: u32) -> f64 {
    if k <= 64 {
        HARMONIC_LUT[k as usize]
    } else {
        let kf = f64::from(k);
        let inv_k = 1.0 / kf;
        let inv_k2 = inv_k * inv_k;
        let inv_k4 = inv_k2 * inv_k2;
        let inv_k6 = inv_k4 * inv_k2;
        // 5-term Euler-Maclaurin expansion; remainder at k = 65 is <= 1.31e-17 (< 0.02 ULP).
        kf.ln() + EULER_MASCHERONI + 0.5 * inv_k - inv_k2 / 12.0 + inv_k4 / 120.0 - inv_k6 / 252.0
    }
}

/// Computes the exact average unsuccessful Binary Search Tree path length $c(n)$ (Liu et al. 2008)
/// in $O(1)$ time:
///
/// $$c(n) = \begin{cases} 0 & n \le 1, \\ 1 & n = 2, \\ 2 H(n - 1) - \frac{2(n - 1)}{n} & n > 2. \end{cases}$$
///
/// Uses a 65-entry exact compile-time `HARMONIC_LUT` for $n - 1 \le 64$ and Euler-Maclaurin
/// asymptotic expansion for $n - 1 > 64$, eliminating Liu et al.'s `27.6%` small-$n$ error at
/// $n = 3$ ($c(3) = 5/3$ exact).
#[inline]
pub fn average_path_length(n: u32) -> f64 {
    if n <= 1 {
        0.0
    } else if n == 2 {
        1.0
    } else {
        let nf = f64::from(n);
        let nm1 = f64::from(n - 1);
        2.0 * harmonic_number(n - 1) - (2.0 * nm1) / nf
    }
}

/// Converts a mean path length $E[h(x)]$ and subsample normalization constant $c(\psi)$ into the
/// Liu et al. (2008) anomaly score $s(x, \psi) = 2^{-E[h(x)] / c(\psi)} \in (0, 1]$
/// (returning `0.5` when $c(\psi) == 0.0$, i.e., $\psi \le 1$).
#[inline]
pub fn anomaly_score_from_mean_path(mean_path_length: f64, normalization_c: f64) -> f64 {
    if normalization_c == 0.0 {
        0.5
    } else {
        (-mean_path_length / normalization_c).exp2()
    }
}

/// Overflow-safe uniform continuous split point strictly satisfying `min_val <= p < max_val`.
#[inline]
fn safe_uniform_split(min_val: f64, max_val: f64, u: f64) -> f64 {
    debug_assert!(min_val.is_finite() && max_val.is_finite() && min_val < max_val);
    let raw = if (min_val >= 0.0) == (max_val >= 0.0) {
        min_val + u * (max_val - min_val)
    } else {
        (1.0 - u) * min_val + u * max_val
    };
    let clamped = if !raw.is_finite() || raw >= max_val {
        max_val.next_down()
    } else if raw < min_val {
        min_val
    } else {
        raw
    };
    canonicalize_f64(clamped)
}

#[derive(Clone, Copy, Debug, Default)]
struct IsoBuildNode {
    is_leaf: bool,
    default_left: bool,
    feature: u32,
    threshold: f64,
    left_child: u32,
    right_child: u32,
    sample_count: u32,
}

#[derive(Clone, Copy, Debug)]
struct IsoDfsFrame {
    node_id: usize,
    start: usize,
    end: usize,
    depth: u32,
}

#[derive(Clone, Copy, Debug)]
struct IsoBfsEntry {
    build_id: usize,
    parent_bfs: u32,
    depth: u32,
}

/// Pre-allocated per-worker scratch workspace for zero-allocation continuous Isolation Tree growth.
struct IsolationWorkerScratch {
    psi: usize,
    n_cols: usize,
    /// Column-major continuous subsample matrix `[col * psi + local_row]`.
    sub_matrix: Vec<f64>,
    sample_row_ids: Vec<u32>,
    node_rows: Vec<u32>,
    node_rows_scratch: Vec<u32>,
    feat_perm: Vec<u32>,
    build_nodes: Vec<IsoBuildNode>,
    dfs_stack: Vec<IsoDfsFrame>,
    bfs_queue: Vec<IsoBfsEntry>,
    compiled_nodes: Vec<TreeNode>,
    compiled_stats: Vec<TreeNodeStat>,
    compiled_num_leaves: u32,
}

impl IsolationWorkerScratch {
    fn new(psi: usize, n_cols: usize, h_lim: u32) -> Self {
        let max_nodes = psi.saturating_mul(2).saturating_sub(1).max(1);
        let mut feat_perm = Vec::with_capacity(n_cols);
        for c in 0..n_cols {
            feat_perm.push(c as u32);
        }
        Self {
            psi,
            n_cols,
            sub_matrix: vec![0.0_f64; psi * n_cols],
            sample_row_ids: vec![0u32; psi],
            node_rows: vec![0u32; psi],
            node_rows_scratch: vec![0u32; psi],
            feat_perm,
            build_nodes: Vec::with_capacity(max_nodes),
            dfs_stack: Vec::with_capacity((h_lim as usize) + 2),
            bfs_queue: Vec::with_capacity(max_nodes),
            compiled_nodes: Vec::with_capacity(max_nodes),
            compiled_stats: Vec::with_capacity(max_nodes),
            compiled_num_leaves: 0,
        }
    }

    fn build_tree_into_compiled(
        &mut self,
        view: RowBlockView<'_>,
        tree_idx: usize,
        n_trees: u32,
        h_lim: u32,
        bootstrap: bool,
        master_rng: &Xoshiro256PlusPlus,
    ) -> Result<()> {
        let n_rows = view.n_rows();
        let psi = self.psi;
        let n_cols = self.n_cols;
        let mut tree_rng = master_rng.fork_stream(tree_idx as u64);

        // 1. Sample `psi` global row indices into `self.sample_row_ids[..psi]` (0 heap allocs).
        sample_isolation_rows(
            n_rows,
            psi,
            bootstrap,
            &mut tree_rng,
            &mut self.sample_row_ids[..psi],
        );

        // 2. Gather continuous `f64` rows into column-major `self.sub_matrix` (0 heap allocs).
        gather_sub_matrix(view, &self.sample_row_ids[..psi], &mut self.sub_matrix)?;

        // 3. Initialize local row indices `0..psi` and reset DFS build buffers.
        for (i, slot) in self.node_rows[..psi].iter_mut().enumerate() {
            *slot = i as u32;
        }
        self.build_nodes.clear();
        self.dfs_stack.clear();
        self.build_nodes.push(IsoBuildNode {
            is_leaf: true,
            sample_count: psi as u32,
            ..IsoBuildNode::default()
        });
        self.dfs_stack.push(IsoDfsFrame {
            node_id: 0,
            start: 0,
            end: psi,
            depth: 0,
        });

        // 4. Grow Isolation Tree iteratively via DFS (zero heap allocations).
        while let Some(frame) = self.dfs_stack.pop() {
            let n_node = frame.end - frame.start;
            if frame.depth >= h_lim || n_node <= 1 {
                continue;
            }

            // Reset feature permutation `0..n_cols` for lazy Fisher-Yates feature selection.
            for (i, slot) in self.feat_perm[..n_cols].iter_mut().enumerate() {
                *slot = i as u32;
            }

            let mut chosen: Option<(u32, f64, bool, usize)> = None;
            let mut remaining = n_cols;
            while remaining > 0 {
                let pick = tree_rng.next_usize_below(remaining);
                self.feat_perm.swap(pick, remaining - 1);
                remaining -= 1;
                let q = self.feat_perm[remaining];
                let col_base = (q as usize) * psi;
                let col_slice = &self.sub_matrix[col_base..col_base + psi];

                let mut finite_count = 0usize;
                let mut nan_count = 0usize;
                let mut min_val = f64::INFINITY;
                let mut max_val = f64::NEG_INFINITY;

                for &local_r in &self.node_rows[frame.start..frame.end] {
                    let v = col_slice[local_r as usize];
                    if v.is_nan() {
                        nan_count += 1;
                    } else {
                        finite_count += 1;
                        if v < min_val {
                            min_val = v;
                        }
                        if v > max_val {
                            max_val = v;
                        }
                    }
                }

                if finite_count >= 1 && (min_val < max_val || nan_count >= 1) {
                    let (threshold, default_left_hint, has_nan) = if min_val < max_val {
                        let u = tree_rng.next_f64();
                        let p_split = safe_uniform_split(min_val, max_val, u);
                        let dl = if nan_count > 0 {
                            (tree_rng.next_u64() & 1) == 0
                        } else {
                            false
                        };
                        (p_split, dl, nan_count > 0)
                    } else {
                        // All finite values equal + at least one NaN -> `{all finite} vs {NaN}`.
                        (f64::INFINITY, false, true)
                    };

                    // Partition `node_rows[frame.start..frame.end]` in-place using `node_rows_scratch`.
                    let mut n_left = 0usize;
                    let mut n_right = 0usize;
                    let active = &mut self.node_rows[frame.start..frame.end];
                    let scratch = &mut self.node_rows_scratch[..n_node];
                    for i in 0..n_node {
                        let local_r = active[i];
                        let v = col_slice[local_r as usize];
                        let goes_left = if v.is_nan() {
                            default_left_hint
                        } else {
                            v <= threshold
                        };
                        if goes_left {
                            active[n_left] = local_r;
                            n_left += 1;
                        } else {
                            scratch[n_right] = local_r;
                            n_right += 1;
                        }
                    }
                    if n_right > 0 {
                        active[n_left..n_node].copy_from_slice(&scratch[..n_right]);
                    }
                    let final_default_left = if has_nan {
                        default_left_hint
                    } else {
                        n_left >= n_right
                    };
                    chosen = Some((q, threshold, final_default_left, n_left));
                    break;
                }
            }

            let Some((q, threshold, default_left, n_left)) = chosen else {
                // All features constant (or all-NaN) on this node -> remain a terminal leaf.
                continue;
            };
            let n_right = n_node - n_left;
            if n_left == 0 || n_right == 0 {
                continue;
            }

            let left_id = self.build_nodes.len();
            let right_id = left_id + 1;
            let child_depth = frame.depth + 1;
            {
                let parent = &mut self.build_nodes[frame.node_id];
                parent.is_leaf = false;
                parent.default_left = default_left;
                parent.feature = q;
                parent.threshold = threshold;
                parent.left_child = left_id as u32;
                parent.right_child = right_id as u32;
            }
            self.build_nodes.push(IsoBuildNode {
                is_leaf: true,
                sample_count: n_left as u32,
                ..IsoBuildNode::default()
            });
            self.build_nodes.push(IsoBuildNode {
                is_leaf: true,
                sample_count: n_right as u32,
                ..IsoBuildNode::default()
            });

            // Push right then left so stack depth is strictly <= h_lim + 1.
            let mid = frame.start + n_left;
            if child_depth < h_lim && n_right > 1 {
                self.dfs_stack.push(IsoDfsFrame {
                    node_id: right_id,
                    start: mid,
                    end: frame.end,
                    depth: child_depth,
                });
            }
            if child_depth < h_lim && n_left > 1 {
                self.dfs_stack.push(IsoDfsFrame {
                    node_id: left_id,
                    start: frame.start,
                    end: mid,
                    depth: child_depth,
                });
            }
        }

        // 5. Compile DFS build nodes into BFS topological `TreeNode`s & `TreeNodeStat`s.
        let n_trees_f = f64::from(n_trees);
        self.bfs_queue.clear();
        self.compiled_nodes.clear();
        self.compiled_stats.clear();
        self.bfs_queue.push(IsoBfsEntry {
            build_id: 0,
            parent_bfs: LEAF_NODE_INDEX,
            depth: 0,
        });

        let mut head = 0usize;
        let mut leaf_counter = 0u32;
        while head < self.bfs_queue.len() {
            let entry = self.bfs_queue[head];
            let bfs_idx = head as u32;
            head += 1;
            let bn = self.build_nodes[entry.build_id];
            let depth_u8 = entry.depth.min(u32::from(u8::MAX)) as u8;
            let node_path_val = canonicalize_f64(
                (f64::from(entry.depth) + average_path_length(bn.sample_count)) / n_trees_f,
            );

            if bn.is_leaf {
                let lid = leaf_counter;
                leaf_counter += 1;
                self.compiled_nodes
                    .push(TreeNode::leaf(node_path_val, lid, depth_u8));
                self.compiled_stats.push(TreeNodeStat {
                    sum_hess: f64::from(bn.sample_count),
                    base_value: node_path_val,
                    split_gain: 0.0,
                    sample_count: bn.sample_count,
                    parent: entry.parent_bfs,
                });
            } else {
                let lc_bfs = self.bfs_queue.len() as u32;
                self.bfs_queue.push(IsoBfsEntry {
                    build_id: bn.left_child as usize,
                    parent_bfs: bfs_idx,
                    depth: entry.depth + 1,
                });
                let rc_bfs = self.bfs_queue.len() as u32;
                self.bfs_queue.push(IsoBfsEntry {
                    build_id: bn.right_child as usize,
                    parent_bfs: bfs_idx,
                    depth: entry.depth + 1,
                });
                self.compiled_nodes.push(TreeNode::numerical_split(
                    bn.feature,
                    bn.threshold,
                    lc_bfs,
                    rc_bfs,
                    bn.default_left,
                    depth_u8,
                ));
                self.compiled_stats.push(TreeNodeStat {
                    sum_hess: f64::from(bn.sample_count),
                    base_value: node_path_val,
                    split_gain: 0.0,
                    sample_count: bn.sample_count,
                    parent: entry.parent_bfs,
                });
            }
        }
        self.compiled_num_leaves = leaf_counter;
        Ok(())
    }

    fn materialize_flat_tree(&self) -> Result<FlatTree> {
        FlatTree::try_new(
            self.n_cols,
            &self.compiled_nodes,
            Some(self.compiled_stats.clone()),
            Vec::new(),
        )
    }
}

/// Zero-allocation exact uniform row sampler writing sorted row IDs into `out[..psi]`.
fn sample_isolation_rows(
    n_rows: usize,
    psi: usize,
    bootstrap: bool,
    rng: &mut Xoshiro256PlusPlus,
    out: &mut [u32],
) {
    if bootstrap {
        for slot in out.iter_mut() {
            *slot = rng.next_usize_below(n_rows) as u32;
        }
        out.sort_unstable();
        return;
    }

    if psi == n_rows {
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = i as u32;
        }
        return;
    }

    if psi <= 2048 && psi.saturating_mul(8) < n_rows {
        // Robert Floyd's Algorithm F: exact uniform subset in `psi` RNG draws (O(psi^2),
        // independent of `n_rows`, strictly sorted output, zero heap allocations).
        for (len, j) in ((n_rows - psi)..n_rows).enumerate() {
            let t = rng.next_usize_below(j + 1) as u32;
            let pick = match out[..len].binary_search(&t) {
                Ok(_) => j as u32,
                Err(_) => t,
            };
            let pos = out[..len].partition_point(|&x| x < pick);
            out.copy_within(pos..len, pos + 1);
            out[pos] = pick;
        }
    } else {
        // Knuth Algorithm S: exact uniform subset in O(n_rows), strictly ascending, zero allocs.
        let mut pos = 0usize;
        for r in 0..n_rows {
            let needed = psi - pos;
            if needed == 0 {
                break;
            }
            let remaining = n_rows - r;
            if rng.next_usize_below(remaining) < needed {
                out[pos] = r as u32;
                pos += 1;
            }
        }
    }
}

/// Gathers `sample_row_ids` from any [`RowBlockView`] into column-major `sub_matrix[col * psi + r]`
/// with zero heap allocations.
fn gather_sub_matrix(
    view: RowBlockView<'_>,
    sample_row_ids: &[u32],
    sub_matrix: &mut [f64],
) -> Result<()> {
    let psi = sample_row_ids.len();
    let n_cols = view.n_cols();
    match view {
        RowBlockView::RowMajorF32(v) => {
            let data = v.data();
            for (local_r, &global_r) in sample_row_ids.iter().enumerate() {
                let row = &data[(global_r as usize) * n_cols..(global_r as usize + 1) * n_cols];
                for (c, &val) in row.iter().enumerate() {
                    sub_matrix[c * psi + local_r] = canonicalize_f64(f64::from(val));
                }
            }
        }
        RowBlockView::RowMajorF64(v) => {
            let data = v.data();
            for (local_r, &global_r) in sample_row_ids.iter().enumerate() {
                let row = &data[(global_r as usize) * n_cols..(global_r as usize + 1) * n_cols];
                for (c, &val) in row.iter().enumerate() {
                    sub_matrix[c * psi + local_r] = canonicalize_f64(val);
                }
            }
        }
        RowBlockView::ColMajorF32(v) => {
            for c in 0..n_cols {
                let col_slice = v.col(c)?;
                let dst = &mut sub_matrix[c * psi..(c + 1) * psi];
                for (local_r, &global_r) in sample_row_ids.iter().enumerate() {
                    dst[local_r] = canonicalize_f64(f64::from(col_slice[global_r as usize]));
                }
            }
        }
        RowBlockView::ColMajorF64(v) => {
            for c in 0..n_cols {
                let col_slice = v.col(c)?;
                let dst = &mut sub_matrix[c * psi..(c + 1) * psi];
                for (local_r, &global_r) in sample_row_ids.iter().enumerate() {
                    dst[local_r] = canonicalize_f64(col_slice[global_r as usize]);
                }
            }
        }
        RowBlockView::CsrF32(v) => {
            sub_matrix.fill(0.0);
            for (local_r, &global_r) in sample_row_ids.iter().enumerate() {
                let (cols, vals) = v.row(global_r as usize)?;
                for (&c, &val) in cols.iter().zip(vals.iter()) {
                    sub_matrix[(c as usize) * psi + local_r] = canonicalize_f64(f64::from(val));
                }
            }
        }
        RowBlockView::CsrF64(v) => {
            sub_matrix.fill(0.0);
            for (local_r, &global_r) in sample_row_ids.iter().enumerate() {
                let (cols, vals) = v.row(global_r as usize)?;
                for (&c, &val) in cols.iter().zip(vals.iter()) {
                    sub_matrix[(c as usize) * psi + local_r] = canonicalize_f64(val);
                }
            }
        }
    }
    Ok(())
}

/// Reusable zero-allocation Isolation Forest training workspace exposed for repeated tree
/// construction and `CountingAllocator` zero-allocation verification (`M7-T10`).
pub struct IsolationBuilderWorkspace {
    config: IsolationForestConfig,
    psi: usize,
    h_lim: u32,
    n_cols: usize,
    workers: PerThreadScratch<IsolationWorkerScratch>,
}

impl core::fmt::Debug for IsolationBuilderWorkspace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("IsolationBuilderWorkspace")
            .field("n_trees", &self.config.n_trees)
            .field("psi", &self.psi)
            .field("h_lim", &self.h_lim)
            .field("n_cols", &self.n_cols)
            .field("num_threads", &self.workers.num_threads())
            .finish()
    }
}

impl IsolationBuilderWorkspace {
    /// Pre-allocates reusable per-worker Isolation Forest scratch buffers for matrices of shape
    /// `(n_rows, n_cols)` and up to `max_threads` threads.
    pub fn try_new(
        config: IsolationForestConfig,
        n_rows: usize,
        n_cols: usize,
        max_threads: usize,
    ) -> Result<Self> {
        config.validate()?;
        if n_cols == 0 {
            return Err(ArborError::InvalidData {
                context: "IsolationBuilderWorkspace::try_new",
                reason: "n_cols must be >= 1, got 0".to_string(),
            });
        }
        let psi = config.max_samples.resolve(n_rows, true)?;
        let h_lim = config
            .max_depth
            .unwrap_or_else(|| (psi.max(2) - 1).ilog2() + 1);
        let workers = PerThreadScratch::try_new_with(max_threads.max(1), |_| {
            IsolationWorkerScratch::new(psi, n_cols, h_lim)
        })?;
        Ok(Self {
            config,
            psi,
            h_lim,
            n_cols,
            workers,
        })
    }

    /// Builds `config.n_trees` Isolation Trees in parallel across `pool` into the workspace's
    /// pre-allocated buffers with **zero heap allocations**, returning total compiled leaves.
    pub fn build_trees_zero_alloc(
        &mut self,
        view: RowBlockView<'_>,
        pool: &ThreadPool,
    ) -> Result<usize> {
        if view.n_cols() != self.n_cols {
            return Err(ArborError::ShapeMismatch {
                context: "IsolationBuilderWorkspace::build_trees_zero_alloc",
                expected: self.n_cols,
                actual: view.n_cols(),
            });
        }
        validate_row_block_no_inf(
            view,
            Some(pool),
            "IsolationBuilderWorkspace::build_trees_zero_alloc",
        )?;
        let master_rng = Xoshiro256PlusPlus::from_seed(self.config.determinism.seed);
        let n_trees = self.config.n_trees;
        let h_lim = self.h_lim;
        let bootstrap = self.config.bootstrap;

        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);
        let total_leaves = AtomicUsize::new(0);
        self.workers
            .for_each_dynamic(pool, n_trees as usize, 1, |_tid, ws, tree_range| {
                for t in tree_range {
                    if first_err
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .is_some()
                    {
                        return;
                    }
                    match ws.build_tree_into_compiled(
                        view,
                        t,
                        n_trees,
                        h_lim,
                        bootstrap,
                        &master_rng,
                    ) {
                        Ok(()) => {
                            total_leaves
                                .fetch_add(ws.compiled_num_leaves as usize, Ordering::Relaxed);
                        }
                        Err(e) => {
                            let mut eg = first_err
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            if eg.is_none() {
                                *eg = Some(e);
                            }
                            return;
                        }
                    }
                }
            })?;

        if let Some(err) = first_err
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            return Err(err);
        }
        Ok(total_leaves.load(Ordering::Relaxed))
    }
}

/// Unsupervised Isolation Forest anomaly detector (Liu, Ting & Zhou 2008).
#[derive(Clone, Debug)]
pub struct IsolationForest {
    config: IsolationForestConfig,
}

impl IsolationForest {
    /// Constructs a validated [`IsolationForest`].
    pub fn new(config: IsolationForestConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the validated [`IsolationForestConfig`].
    #[inline]
    pub fn config(&self) -> &IsolationForestConfig {
        &self.config
    }

    /// Fits an Isolation Forest directly over raw continuous values in `view`.
    ///
    /// Rejects `±inf` upfront at the lexicographically earliest `(row, col)` while supporting
    /// `NaN` values cleanly via random missing routing (or `{all finite} vs {NaN}` isolation).
    ///
    /// # Errors
    /// Returns [`ArborError`] if `view` is empty, contains `±inf`, or pool initialization fails.
    pub fn fit_block(&self, view: RowBlockView<'_>) -> Result<FittedIsolationForest> {
        let pool = ThreadPool::from_config(&self.config.parallelism)?;
        self.fit_block_with_pool(view, &pool)
    }

    /// Fits an Isolation Forest directly over raw continuous values in `view` using an existing
    /// [`ThreadPool`].
    ///
    /// # Errors
    /// Returns [`ArborError`] if `view` is empty or contains `±inf`.
    pub fn fit_block_with_pool(
        &self,
        view: RowBlockView<'_>,
        pool: &ThreadPool,
    ) -> Result<FittedIsolationForest> {
        validate_row_block_no_inf(view, Some(pool), "IsolationForest::fit_block_with_pool")?;

        let n_rows = view.n_rows();
        let n_cols = view.n_cols();
        let psi = self.config.max_samples.resolve(n_rows, true)?;
        let h_lim = self
            .config
            .max_depth
            .unwrap_or_else(|| (psi.max(2) - 1).ilog2() + 1);
        let n_trees = self.config.n_trees;
        let n_trees_usize = n_trees as usize;
        let master_rng = Xoshiro256PlusPlus::from_seed(self.config.determinism.seed);

        let mut worker_scratch = PerThreadScratch::try_new_with(pool.num_threads(), |_| {
            IsolationWorkerScratch::new(psi, n_cols, h_lim)
        })?;
        let tree_slots: Vec<Mutex<Option<FlatTree>>> =
            (0..n_trees_usize).map(|_| Mutex::new(None)).collect();
        let first_err: Mutex<Option<ArborError>> = Mutex::new(None);

        worker_scratch.for_each_dynamic(pool, n_trees_usize, 1, |_tid, ws, tree_range| {
            for t in tree_range {
                if first_err
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .is_some()
                {
                    return;
                }
                match ws
                    .build_tree_into_compiled(
                        view,
                        t,
                        n_trees,
                        h_lim,
                        self.config.bootstrap,
                        &master_rng,
                    )
                    .and_then(|()| ws.materialize_flat_tree())
                {
                    Ok(tree) => {
                        *tree_slots[t]
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(tree);
                    }
                    Err(e) => {
                        let mut eg = first_err
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        if eg.is_none() {
                            *eg = Some(e);
                        }
                        return;
                    }
                }
            }
        })?;

        if let Some(err) = first_err
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
        {
            return Err(err);
        }

        let mut trees = Vec::with_capacity(n_trees_usize);
        for (t, cell) in tree_slots.into_iter().enumerate() {
            let Some(tree) = cell
                .into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
            else {
                return Err(ArborError::InvalidData {
                    context: "IsolationForest::fit_block_with_pool",
                    reason: format!("missing built isolation tree {t}"),
                });
            };
            trees.push(tree);
        }

        let ensemble =
            TreeEnsemble::try_new(n_cols, vec![0.0_f64], PostTransform::Identity, trees)?;
        let normalization_c = average_path_length(psi as u32);

        // Calibrate `threshold` at the exact `(1.0 - contamination)` empirical training quantile.
        let mut train_scores = vec![0.0_f64; n_rows];
        ensemble.predict_block_into(view, false, &mut train_scores, pool)?;
        for s in &mut train_scores {
            *s = anomaly_score_from_mean_path(*s, normalization_c);
        }
        train_scores.sort_unstable_by(f64::total_cmp);
        let q_idx = ((1.0 - self.config.contamination) * (n_rows as f64))
            .floor()
            .clamp(0.0, (n_rows - 1) as f64) as usize;
        let threshold = train_scores[q_idx];

        Ok(FittedIsolationForest {
            config: self.config,
            ensemble,
            subsample_size: psi,
            normalization_c,
            threshold,
        })
    }

    /// Fits an Isolation Forest directly from a dense row-major `f32` matrix view.
    ///
    /// # Errors
    /// Propagates any error from [`Self::fit_block`].
    pub fn fit_row_major_f32(&self, view: RowMajorView<'_, f32>) -> Result<FittedIsolationForest> {
        self.fit_block(RowBlockView::from(view))
    }

    /// Fits an Isolation Forest directly from a dense row-major `f64` matrix view.
    ///
    /// # Errors
    /// Propagates any error from [`Self::fit_block`].
    pub fn fit_row_major_f64(&self, view: RowMajorView<'_, f64>) -> Result<FittedIsolationForest> {
        self.fit_block(RowBlockView::from(view))
    }
}

/// Fitted Isolation Forest anomaly detection model.
#[derive(Clone, Debug)]
pub struct FittedIsolationForest {
    config: IsolationForestConfig,
    ensemble: TreeEnsemble,
    subsample_size: usize,
    normalization_c: f64,
    threshold: f64,
}

impl FittedIsolationForest {
    /// Returns the configuration used to fit this Isolation Forest.
    #[inline]
    pub fn config(&self) -> &IsolationForestConfig {
        &self.config
    }

    /// Underlying [`TreeEnsemble`] whose raw prediction equals the exact mean path length $E[h(x)]$.
    #[inline]
    pub fn ensemble(&self) -> &TreeEnsemble {
        &self.ensemble
    }

    /// Consumes `self`, returning the underlying [`TreeEnsemble`].
    #[inline]
    pub fn into_ensemble(self) -> TreeEnsemble {
        self.ensemble
    }

    /// Number of input features expected at inference.
    #[inline]
    pub fn n_features(&self) -> usize {
        self.ensemble.n_features()
    }

    /// Number of isolation trees in the forest.
    #[inline]
    pub fn num_trees(&self) -> usize {
        self.ensemble.num_trees()
    }

    /// Effective per-tree subsample size $\psi \in [1, n_{\text{rows}}]$.
    #[inline]
    pub fn subsample_size(&self) -> usize {
        self.subsample_size
    }

    /// Normalization constant $c(\psi)$ used in $s(x, \psi) = 2^{-E[h(x)] / c(\psi)}$.
    #[inline]
    pub fn normalization_c(&self) -> f64 {
        self.normalization_c
    }

    /// Calibrated anomaly score threshold at the `(1.0 - contamination)` empirical training
    /// quantile (`score >= threshold` flags an anomaly).
    #[inline]
    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    /// Computes exact mean path length $E[h(x)]$ for a single `f32` row (`0`-ULP identical to
    /// `self.ensemble().predict_row_f32(row)`).
    #[inline]
    pub fn mean_path_length_row_f32(&self, row: &[f32]) -> Result<f64> {
        self.ensemble.predict_row_f32(row)
    }

    /// Computes exact mean path length $E[h(x)]$ for a single `f64` row (`0`-ULP identical to
    /// `self.ensemble().predict_row_f64(row)`).
    #[inline]
    pub fn mean_path_length_row_f64(&self, row: &[f64]) -> Result<f64> {
        self.ensemble.predict_row_f64(row)
    }

    /// Computes the anomaly score $s(x, \psi) \in (0, 1]$ for a single `f32` row.
    #[inline]
    pub fn anomaly_score_row_f32(&self, row: &[f32]) -> Result<f64> {
        let eh = self.mean_path_length_row_f32(row)?;
        Ok(anomaly_score_from_mean_path(eh, self.normalization_c))
    }

    /// Computes the anomaly score $s(x, \psi) \in (0, 1]$ for a single `f64` row.
    #[inline]
    pub fn anomaly_score_row_f64(&self, row: &[f64]) -> Result<f64> {
        let eh = self.mean_path_length_row_f64(row)?;
        Ok(anomaly_score_from_mean_path(eh, self.normalization_c))
    }

    /// Zero-allocation parallel batch anomaly score evaluation into `out` (`len == view.n_rows()`).
    pub fn anomaly_score_block_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
        pool: &ThreadPool,
    ) -> Result<()> {
        self.ensemble.predict_block_into(view, false, out, pool)?;
        let norm_c = self.normalization_c;
        for s in out.iter_mut() {
            *s = anomaly_score_from_mean_path(*s, norm_c);
        }
        Ok(())
    }

    /// Pool-free sequential batch anomaly score evaluation over any [`RowBlockView`] into `out`.
    ///
    /// # Errors
    /// Propagates any shape or invalid-float error from [`TreeEnsemble::predict_block_seq_into`].
    pub fn anomaly_score_block_seq_into(
        &self,
        view: RowBlockView<'_>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble.predict_block_seq_into(view, false, out)?;
        let norm_c = self.normalization_c;
        for s in out.iter_mut() {
            *s = anomaly_score_from_mean_path(*s, norm_c);
        }
        Ok(())
    }

    /// Pool-free sequential batch anomaly score evaluation over a row-major `f32` matrix view.
    ///
    /// # Errors
    /// Propagates any shape or invalid-float error.
    pub fn anomaly_score_row_major_f32_seq_into(
        &self,
        view: RowMajorView<'_, f32>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_row_major_f32_seq_into(view, false, out)?;
        let norm_c = self.normalization_c;
        for s in out.iter_mut() {
            *s = anomaly_score_from_mean_path(*s, norm_c);
        }
        Ok(())
    }

    /// Pool-free sequential batch anomaly score evaluation over a row-major `f64` matrix view.
    ///
    /// # Errors
    /// Propagates any shape or invalid-float error.
    pub fn anomaly_score_row_major_f64_seq_into(
        &self,
        view: RowMajorView<'_, f64>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_row_major_f64_seq_into(view, false, out)?;
        let norm_c = self.normalization_c;
        for s in out.iter_mut() {
            *s = anomaly_score_from_mean_path(*s, norm_c);
        }
        Ok(())
    }

    /// Pool-free sequential batch anomaly score evaluation over a column-major `f32` matrix view.
    ///
    /// # Errors
    /// Propagates any shape or invalid-float error.
    pub fn anomaly_score_col_major_f32_seq_into(
        &self,
        view: ColMajorView<'_, f32>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_col_major_f32_seq_into(view, false, out)?;
        let norm_c = self.normalization_c;
        for s in out.iter_mut() {
            *s = anomaly_score_from_mean_path(*s, norm_c);
        }
        Ok(())
    }

    /// Pool-free sequential batch anomaly score evaluation over a column-major `f64` matrix view.
    ///
    /// # Errors
    /// Propagates any shape or invalid-float error.
    pub fn anomaly_score_col_major_f64_seq_into(
        &self,
        view: ColMajorView<'_, f64>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble
            .predict_col_major_f64_seq_into(view, false, out)?;
        let norm_c = self.normalization_c;
        for s in out.iter_mut() {
            *s = anomaly_score_from_mean_path(*s, norm_c);
        }
        Ok(())
    }

    /// Pool-free sequential batch anomaly score evaluation over a CSR `f32` matrix view.
    ///
    /// # Errors
    /// Propagates any shape or invalid-float error.
    pub fn anomaly_score_csr_f32_seq_into(
        &self,
        view: CsrView<'_, f32>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble.predict_csr_f32_seq_into(view, false, out)?;
        let norm_c = self.normalization_c;
        for s in out.iter_mut() {
            *s = anomaly_score_from_mean_path(*s, norm_c);
        }
        Ok(())
    }

    /// Pool-free sequential batch anomaly score evaluation over a CSR `f64` matrix view.
    ///
    /// # Errors
    /// Propagates any shape or invalid-float error.
    pub fn anomaly_score_csr_f64_seq_into(
        &self,
        view: CsrView<'_, f64>,
        out: &mut [f64],
    ) -> Result<()> {
        self.ensemble.predict_csr_f64_seq_into(view, false, out)?;
        let norm_c = self.normalization_c;
        for s in out.iter_mut() {
            *s = anomaly_score_from_mean_path(*s, norm_c);
        }
        Ok(())
    }

    /// Computes anomaly scores for all rows in `view`.
    pub fn anomaly_score_block(&self, view: RowBlockView<'_>) -> Result<Vec<f64>> {
        if view.n_cols() != self.n_features() {
            return Err(ArborError::ShapeMismatch {
                context: "FittedIsolationForest::anomaly_score_block",
                expected: self.n_features(),
                actual: view.n_cols(),
            });
        }
        let mut out = vec![0.0_f64; view.n_rows()];
        let work = view.n_rows().saturating_mul(self.num_trees().max(1));
        if work < CONVENIENCE_PARALLEL_PREDICT_WORK {
            self.anomaly_score_block_seq_into(view, &mut out)?;
        } else {
            let pool = ThreadPool::from_config(&self.config.parallelism)?;
            self.anomaly_score_block_into(view, &mut out, &pool)?;
        }
        Ok(out)
    }

    /// Computes anomaly scores for a dense row-major `f32` matrix view.
    pub fn anomaly_score_row_major_f32(&self, view: RowMajorView<'_, f32>) -> Result<Vec<f64>> {
        self.anomaly_score_block(RowBlockView::from(view))
    }

    /// Computes anomaly scores for a dense row-major `f64` matrix view.
    pub fn anomaly_score_row_major_f64(&self, view: RowMajorView<'_, f64>) -> Result<Vec<f64>> {
        self.anomaly_score_block(RowBlockView::from(view))
    }

    /// Returns `true` iff `anomaly_score_row_f32(row)? >= self.threshold()`.
    #[inline]
    pub fn predict_is_anomaly_row_f32(&self, row: &[f32]) -> Result<bool> {
        Ok(self.anomaly_score_row_f32(row)? >= self.threshold)
    }

    /// Returns `true` iff `anomaly_score_row_f64(row)? >= self.threshold()`.
    #[inline]
    pub fn predict_is_anomaly_row_f64(&self, row: &[f64]) -> Result<bool> {
        Ok(self.anomaly_score_row_f64(row)? >= self.threshold)
    }

    /// Flags anomalies (`score >= self.threshold()`) for all rows in `view`.
    pub fn predict_is_anomaly_block(&self, view: RowBlockView<'_>) -> Result<Vec<bool>> {
        let scores = self.anomaly_score_block(view)?;
        Ok(scores.into_iter().map(|s| s >= self.threshold).collect())
    }

    /// Flags anomalies (`score >= self.threshold()`) for a dense row-major `f32` matrix view.
    pub fn predict_is_anomaly_row_major_f32(
        &self,
        view: RowMajorView<'_, f32>,
    ) -> Result<Vec<bool>> {
        self.predict_is_anomaly_block(RowBlockView::from(view))
    }

    /// Flags anomalies (`score >= self.threshold()`) for a dense row-major `f64` matrix view.
    pub fn predict_is_anomaly_row_major_f64(
        &self,
        view: RowMajorView<'_, f64>,
    ) -> Result<Vec<bool>> {
        self.predict_is_anomaly_block(RowBlockView::from(view))
    }
}
