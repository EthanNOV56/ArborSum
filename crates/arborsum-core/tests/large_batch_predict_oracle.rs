//! Independent safe scalar-oracle differential tests for large-batch, guided-dynamic parallel,
//! 1-indexed `FlatArrayTree`, and 2D L1d-tiled AVX2 `FlatArrayTreeF32` inference.
//!
//! Strictly adheres to the Independent-Oracle Rule (`AGENTS.md` §4): the reference evaluator
//! traverses `FlatTree::nodes()` directly from first principles in safe Rust with zero shared
//! fast-path helpers, verifying `0`-ULP bit identity (`single == seq == 1T == 4T == 14T`) across:
//! - `LE`, `STRICT_LT`, and `MIXED` splits; uniform `default_left`, uniform `default_right`, and
//!   mixed missing directions;
//! - Depths `0..=12` (stumps, balanced & skewed short-branch `FlatArrayTree`/`FlatArrayTreeF32`
//!   depths `1..=6`, sparse & dense Hybrid Top-6 depths `7..=12`, and mixed-depth ensembles);
//! - Multi-output `K = 1` and `K = 4` across `Identity`, `Sigmoid`, `Exp`, and `Softmax`;
//! - All 6 `RowBlockView` variants (`RowMajor`, `ColMajor`, `Csr`; `f32` & `f64`) plus strided
//!   `ColMajor` with `±inf` sentinel padding;
//! - Non-tile-aligned batch sizes (`B = 1, 7, 8, 16, 24, 32, 48, 63, 64, 65, 95, 96, 97, 512,
//!   1000, 5000, 10003`);
//! - All three Hybrid Top-6 (`max_depth > 6`) depth-6 frontier density regimes (`ones == 64`
//!   complete, `48 <= ones < 64` high-density RF/ET, `1 <= ones < 48` sparse leaf-wise / deep
//!   chains up to `d = 260`), plus zero-allocation (`CountingAllocator == 0`) verification;
//! - Adversarial numerical vectors (`f64` thresholds bracketing `f32` representable boundaries,
//!   `±f32::MAX`, `±f32::MIN_POSITIVE`, `±f32::from_bits(1)`, `-0.0`, `+0.0`, `±1e-50`, `±1e13`,
//!   `+inf` splits, `NaN` columns, and earliest-row `±inf` / categorical fractional rejection).

#![deny(unsafe_code)]

use arborsum_core::dataset::{ColMajorView, CsrView, RowBlockView, RowMajorView};
use arborsum_core::error::ArborError;
use arborsum_core::parallel::ThreadPool;
use arborsum_core::rng::Xoshiro256PlusPlus;
use arborsum_core::tree::{
    FlatTree, LGB_ZERO_AS_MISSING_THRESHOLD, PostTransform, TreeEnsemble, TreeNode,
};

#[cfg(not(miri))]
#[allow(unsafe_code)]
mod counting_alloc {
    use core::alloc::{GlobalAlloc, Layout};
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::alloc::System;
    use std::sync::{RwLock, RwLockReadGuard, RwLockWriteGuard};

    pub(super) struct CountingAllocator;

    static TRACKING: AtomicBool = AtomicBool::new(false);
    static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
    static REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
    static ALLOC_LOCK: RwLock<()> = RwLock::new(());

    // SAFETY: Every method delegates directly to `std::alloc::System` with identical arguments
    // after updating lock-free atomic counters.
    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            if TRACKING.load(Ordering::Relaxed) {
                ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            }
            // SAFETY: Caller upholds the `GlobalAlloc::alloc` contract for `layout`.
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: Caller upholds the `GlobalAlloc::dealloc` contract for `(ptr, layout)`.
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            if TRACKING.load(Ordering::Relaxed) {
                ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            }
            // SAFETY: Caller upholds the `GlobalAlloc::alloc_zeroed` contract for `layout`.
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            if TRACKING.load(Ordering::Relaxed) {
                REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            }
            // SAFETY: Caller upholds the `GlobalAlloc::realloc` contract for `(ptr, layout, new_size)`.
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    #[global_allocator]
    static GLOBAL: CountingAllocator = CountingAllocator;

    pub(super) fn shared_guard() -> RwLockReadGuard<'static, ()> {
        ALLOC_LOCK.read().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn exclusive_guard() -> RwLockWriteGuard<'static, ()> {
        ALLOC_LOCK.write().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn reset_and_start() {
        ALLOC_CALLS.store(0, Ordering::SeqCst);
        REALLOC_CALLS.store(0, Ordering::SeqCst);
        TRACKING.store(true, Ordering::SeqCst);
    }

    pub(super) fn stop_and_read() -> (usize, usize) {
        TRACKING.store(false, Ordering::SeqCst);
        (
            ALLOC_CALLS.load(Ordering::SeqCst),
            REALLOC_CALLS.load(Ordering::SeqCst),
        )
    }
}

#[cfg(not(miri))]
fn shared_test_guard() -> impl Drop {
    counting_alloc::shared_guard()
}

#[cfg(miri)]
struct NoopGuard;
#[cfg(miri)]
impl Drop for NoopGuard {
    fn drop(&mut self) {}
}
#[cfg(miri)]
fn shared_test_guard() -> NoopGuard {
    NoopGuard
}

/// Independent safe scalar oracle traversing a single [`FlatTree`] from first principles.
fn oracle_eval_tree(tree: &FlatTree, row: &[f64]) -> f64 {
    let nodes = tree.nodes();
    let bitsets = tree.cat_bitsets();
    let mut idx = 0usize;
    loop {
        let node = &nodes[idx];
        if node.is_leaf() {
            return node.leaf_value();
        }
        let val = row[node.feature as usize];
        let go_left = if node.is_categorical() {
            if val.is_nan() {
                node.default_left()
            } else {
                let v = if val == 0.0 { 0.0 } else { val };
                assert_eq!(v.fract(), 0.0, "oracle expects integer category");
                if node.is_cat_right_bitset() {
                    if v < 0.0 || v > f64::from(u32::MAX) {
                        true
                    } else {
                        let code = v as u32;
                        let w = (code >> 6) as usize;
                        let in_right = w < usize::from(node.cat_bitset_words)
                            && ((bitsets[node.cat_bitset_offset as usize + w] >> (code & 63)) & 1)
                                != 0;
                        !in_right
                    }
                } else if v < 0.0 || v > f64::from(u32::MAX) {
                    node.default_left()
                } else {
                    let code = v as u32;
                    let w = (code >> 6) as usize;
                    if w >= usize::from(node.cat_bitset_words) {
                        node.default_left()
                    } else {
                        ((bitsets[node.cat_bitset_offset as usize + w] >> (code & 63)) & 1) != 0
                    }
                }
            }
        } else {
            let is_missing = val.is_nan()
                || (node.is_zero_as_missing() && val.abs() <= LGB_ZERO_AS_MISSING_THRESHOLD);
            if is_missing {
                node.default_left()
            } else if node.is_strict_lt() {
                val < node.threshold()
            } else {
                val <= node.threshold()
            }
        };
        idx = if go_left {
            node.left_child as usize
        } else {
            node.right_child() as usize
        };
    }
}

/// Independent safe scalar oracle evaluating an entire [`TreeEnsemble`] on one `f64` row.
fn oracle_eval_ensemble_row(ens: &TreeEnsemble, row: &[f64], raw_margin: bool) -> Vec<f64> {
    let k = ens.num_outputs();
    let mut out = ens.base_scores().to_vec();
    for (t_idx, tree) in ens.flat_trees().unwrap().iter().enumerate() {
        out[t_idx % k] += oracle_eval_tree(tree, row);
    }
    if !raw_margin {
        match ens.post_transform() {
            PostTransform::Identity => {}
            PostTransform::Sigmoid => {
                for v in &mut out {
                    let x = *v;
                    *v = if x >= 0.0 {
                        1.0 / (1.0 + (-x).exp())
                    } else {
                        let e = x.exp();
                        e / (1.0 + e)
                    };
                }
            }
            PostTransform::Exp => {
                for v in &mut out {
                    *v = v.clamp(-500.0, 500.0).exp();
                }
            }
            PostTransform::Softmax => {
                let m = out.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut sum = 0.0_f64;
                for v in &mut out {
                    *v = (*v - m).exp();
                    sum += *v;
                }
                if sum > 0.0 && sum.is_finite() {
                    for v in &mut out {
                        *v /= sum;
                    }
                }
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
enum CmpMode {
    Le,
    Lt,
    Mixed,
}

#[derive(Clone, Copy)]
enum DefaultDir {
    AllLeft,
    AllRight,
    Mixed,
}

/// Builds a validated topological numerical [`FlatTree`] of exact depth `depth` with configurable
/// comparison flags, missing-value directions, leaf scale, and balanced/skewed shape.
#[allow(clippy::too_many_arguments)]
fn build_numerical_tree(
    rng: &mut Xoshiro256PlusPlus,
    n_features: usize,
    depth: usize,
    cmp: CmpMode,
    def: DefaultDir,
    skewed: bool,
    thresholds: &[f64],
    leaf_scale: f64,
) -> FlatTree {
    if depth == 0 {
        let leaf = (rng.next_f64() - 0.5) * 2.0 * leaf_scale;
        return FlatTree::try_stump(n_features, leaf, None).unwrap();
    }

    struct TempNode {
        is_leaf: bool,
        feature: u32,
        threshold: f64,
        default_left: bool,
        strict_lt: bool,
        left: usize,
        right: usize,
        leaf_value: f64,
        depth: usize,
    }

    let mut nodes = vec![TempNode {
        is_leaf: true,
        feature: 0,
        threshold: 0.0,
        default_left: true,
        strict_lt: false,
        left: 0,
        right: 0,
        leaf_value: 0.0,
        depth: 0,
    }];

    let mut cursor = 0usize;
    let mut split_counter = 0usize;
    while cursor < nodes.len() {
        let d = nodes[cursor].depth;
        if d < depth {
            let expand = if skewed {
                cursor == 0 || d == 0 || (cursor % 3 != 1 && nodes.len() < 192)
            } else {
                d < 7 || (cursor.is_multiple_of(4) && nodes.len() < 320)
            };
            if expand {
                let left = nodes.len();
                let right = left + 1;
                let feat = ((rng.next_u64() as usize) % n_features) as u32;
                let threshold = thresholds[(rng.next_u64() as usize) % thresholds.len()];
                let default_left = match def {
                    DefaultDir::AllLeft => true,
                    DefaultDir::AllRight => false,
                    DefaultDir::Mixed => (rng.next_u64() & 1) == 0,
                };
                let strict_lt = match cmp {
                    CmpMode::Le => false,
                    CmpMode::Lt => true,
                    CmpMode::Mixed => (split_counter & 1) == 0,
                };
                split_counter += 1;
                nodes[cursor].is_leaf = false;
                nodes[cursor].feature = feat;
                nodes[cursor].threshold = threshold;
                nodes[cursor].default_left = default_left;
                nodes[cursor].strict_lt = strict_lt;
                nodes[cursor].left = left;
                nodes[cursor].right = right;
                for _ in 0..2 {
                    nodes.push(TempNode {
                        is_leaf: true,
                        feature: 0,
                        threshold: 0.0,
                        default_left: true,
                        strict_lt: false,
                        left: 0,
                        right: 0,
                        leaf_value: (rng.next_f64() - 0.5) * 2.0 * leaf_scale,
                        depth: d + 1,
                    });
                }
            }
        }
        cursor += 1;
    }

    while nodes.iter().map(|n| n.depth).max().unwrap_or(0) < depth {
        let deepest = nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.is_leaf)
            .max_by_key(|(_, n)| n.depth)
            .map(|(i, _)| i)
            .unwrap();
        let d = nodes[deepest].depth;
        let left = nodes.len();
        let right = left + 1;
        let feat = ((rng.next_u64() as usize) % n_features) as u32;
        let threshold = thresholds[(rng.next_u64() as usize) % thresholds.len()];
        let default_left = match def {
            DefaultDir::AllLeft => true,
            DefaultDir::AllRight => false,
            DefaultDir::Mixed => (rng.next_u64() & 1) == 0,
        };
        let strict_lt = match cmp {
            CmpMode::Le => false,
            CmpMode::Lt => true,
            CmpMode::Mixed => (split_counter & 1) == 0,
        };
        split_counter += 1;
        nodes[deepest].is_leaf = false;
        nodes[deepest].feature = feat;
        nodes[deepest].threshold = threshold;
        nodes[deepest].default_left = default_left;
        nodes[deepest].strict_lt = strict_lt;
        nodes[deepest].left = left;
        nodes[deepest].right = right;
        for _ in 0..2 {
            nodes.push(TempNode {
                is_leaf: true,
                feature: 0,
                threshold: 0.0,
                default_left: true,
                strict_lt: false,
                left: 0,
                right: 0,
                leaf_value: (rng.next_f64() - 0.5) * 2.0 * leaf_scale,
                depth: d + 1,
            });
        }
    }

    let mut leaf_id = 0u32;
    let flat: Vec<TreeNode> = nodes
        .iter()
        .map(|n| {
            let depth_u8 = n.depth.min(usize::from(u8::MAX)) as u8;
            if n.is_leaf {
                let id = leaf_id;
                leaf_id += 1;
                TreeNode::leaf(n.leaf_value, id, depth_u8)
            } else {
                TreeNode::numerical_split_with_flags(
                    n.feature,
                    n.threshold,
                    n.left as u32,
                    n.right as u32,
                    n.default_left,
                    n.strict_lt,
                    false,
                    depth_u8,
                )
            }
        })
        .collect();
    FlatTree::try_new(n_features, &flat, None, Vec::new()).unwrap()
}

fn assert_bits_eq(actual: &[f64], expected: &[f64], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{label}: 0-ULP bit mismatch at idx={i} (actual={a:?} [0x{:016x}], expected={e:?} [0x{:016x}])",
            a.to_bits(),
            e.to_bits()
        );
    }
}

/// Checks strict `0`-ULP bit equality for all non-transcendental paths, `<= 4` ULP parity on
/// native targets when comparing against an independent `std::f64::exp` oracle (since `math::exp_f64`
/// is `< 0.79 ULP` from exact `e^x`, so `exp_f64` vs host libm differs by `<= 1.29 ULP`, and in
/// Softmax `e_i / sum_j(e_j)` opposite-sign numerator/denominator deviations plus `0.5 ULP`
/// division rounding give `<= 4 ULP`, while all internal paths match to strict `0` ULP), and tight
/// relative parity under Miri where host `std::f64::exp` has intentional interpreter nondeterminism.
fn assert_pred_eq(actual: &[f64], expected: &[f64], uses_exp_transform: bool, label: &str) {
    #[cfg(miri)]
    if uses_exp_transform {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            let tol = 1e-12 * e.abs().max(1.0);
            assert!(
                (a - e).abs() <= tol,
                "{label}: Miri transcendental mismatch at idx={i} (actual={a:?}, expected={e:?}, diff={:e})",
                (a - e).abs()
            );
        }
        return;
    }
    if uses_exp_transform {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            let ulp_diff = a.to_bits().abs_diff(e.to_bits());
            assert!(
                ulp_diff <= 4,
                "{label}: transcendental ULP mismatch ({ulp_diff} > 4) at idx={i} (actual={a:?} [0x{:016x}], expected={e:?} [0x{:016x}])",
                a.to_bits(),
                e.to_bits()
            );
        }
        return;
    }
    assert_bits_eq(actual, expected, label);
}

fn to_col_major<T: Copy + Default>(
    rm: &[T],
    n_rows: usize,
    n_cols: usize,
    stride: usize,
    pad: T,
) -> Vec<T> {
    let mut cm = vec![pad; n_cols * stride];
    for r in 0..n_rows {
        for c in 0..n_cols {
            cm[c * stride + r] = rm[r * n_cols + c];
        }
    }
    cm
}

fn to_csr_f32(rm: &[f32], n_rows: usize, n_cols: usize) -> (Vec<usize>, Vec<u32>, Vec<f32>) {
    let mut indptr = Vec::with_capacity(n_rows + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0);
    for r in 0..n_rows {
        for c in 0..n_cols {
            let v = rm[r * n_cols + c];
            if v != 0.0 || v.is_nan() {
                indices.push(c as u32);
                values.push(v);
            }
        }
        indptr.push(indices.len());
    }
    (indptr, indices, values)
}

fn to_csr_f64(rm: &[f64], n_rows: usize, n_cols: usize) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
    let mut indptr = Vec::with_capacity(n_rows + 1);
    let mut indices = Vec::new();
    let mut values = Vec::new();
    indptr.push(0);
    for r in 0..n_rows {
        for c in 0..n_cols {
            let v = rm[r * n_cols + c];
            if v != 0.0 || v.is_nan() {
                indices.push(c as u32);
                values.push(v);
            }
        }
        indptr.push(indices.len());
    }
    (indptr, indices, values)
}

/// Exhaustively verifies `f64` split threshold -> `f32` AVX2 `FlatArrayTreeF32` narrowing across
/// EVERY tricky IEEE-754 boundary (`±f32::MAX`, `±f32::MIN_POSITIVE`, `±f32::from_bits(1)`,
/// `-0.0`, `+0.0`, `±1e-50`, `±1e13`, `±f64::MAX`, `+inf`, midpoints between consecutive `f32`
/// values, `NaN`, and `LE`/`LT`/`MIXED` × `default_left`/`default_right`/`mixed`) at `0` ULP.
#[test]
fn large_batch_f32_threshold_narrowing_adversarial_zero_ulp_oracle() {
    let _guard = shared_test_guard();
    let anchors: &[f32] = &[
        -f32::MAX,
        -1.0e8_f32,
        -1.0_f32,
        -f32::MIN_POSITIVE,
        -f32::from_bits(1),
        -0.0_f32,
        0.0_f32,
        f32::from_bits(1),
        f32::MIN_POSITIVE,
        1.0_f32,
        1.0e8_f32,
        f32::MAX,
    ];

    let mut thresholds = vec![
        -f64::MAX,
        -1.0e50_f64,
        -1.0e13_f64,
        -1.0e-50_f64,
        -0.0_f64,
        0.0_f64,
        1.0e-50_f64,
        1.0e-9_f64,
        1.0e13_f64,
        1.0e50_f64,
        f64::INFINITY,
    ];
    for &a in anchors {
        let af = f64::from(a);
        thresholds.push(af);
        if af.is_finite() {
            thresholds.push(af.next_down());
            thresholds.push(af.next_up());
            // Midpoints between adjacent `f32`s that round down or up when cast to `f32`.
            if a.is_finite() && a != f32::MAX {
                let up = f64::from(a.next_up());
                let mid = af + (up - af) * 0.25;
                let mid_hi = af + (up - af) * 0.75;
                if mid.is_finite() {
                    thresholds.push(mid);
                }
                if mid_hi.is_finite() {
                    thresholds.push(mid_hi);
                }
            }
        }
    }

    let mut val_pool: Vec<f32> = Vec::new();
    for &a in anchors {
        val_pool.push(a);
        if a != f32::MIN {
            val_pool.push(a.next_down());
        }
        if a != f32::MAX {
            val_pool.push(a.next_up());
        }
    }
    val_pool.push(f32::NAN);

    const N_COLS: usize = 8;
    let n_rows: usize = if cfg!(miri) { 67 } else { 1003 };
    let mut rng = Xoshiro256PlusPlus::from_seed(0xA5A5_F32B_0001_u64);

    let mut x_f32 = vec![0.0_f32; n_rows * N_COLS];
    for (r, row) in x_f32.as_chunks_mut::<N_COLS>().0.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = if c == 6 {
                f32::NAN // all-NaN column
            } else if c == 7 {
                -0.0_f32 // constant -0.0 column
            } else {
                val_pool[(r * 7 + c * 13 + (rng.next_u64() as usize)) % val_pool.len()]
            };
        }
    }
    let x_f64: Vec<f64> = x_f32.iter().map(|&v| f64::from(v)).collect();

    let scales: &[f64] = if cfg!(miri) {
        &[1.0]
    } else {
        &[1.0e-50, 1.0e-9, 1.0, 1.0e8, 1.0e13]
    };

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();

    for &leaf_scale in scales {
        for cmp in [CmpMode::Le, CmpMode::Lt, CmpMode::Mixed] {
            for def in [DefaultDir::AllLeft, DefaultDir::AllRight, DefaultDir::Mixed] {
                let mut trees = Vec::new();
                // Mix depths 0..=8 (stumps, FlatArrayTreeF32 1..=6 balanced & skewed, and hybrid 7..8)
                // to exercise 2D tree-batch transitions and every depth specialization.
                let depths: &[usize] = if cfg!(miri) {
                    &[0, 1, 3, 6, 7]
                } else {
                    &[0, 1, 2, 3, 4, 5, 6, 6, 6, 7, 8, 6, 4, 0, 5, 6, 6, 6]
                };
                for (i, &d) in depths.iter().enumerate() {
                    trees.push(build_numerical_tree(
                        &mut rng,
                        N_COLS,
                        d,
                        cmp,
                        def,
                        (i & 1) == 1,
                        &thresholds,
                        leaf_scale,
                    ));
                }
                let ens = TreeEnsemble::try_new(
                    N_COLS,
                    vec![0.125 * leaf_scale],
                    PostTransform::Identity,
                    trees,
                )
                .unwrap();

                let mut oracle = vec![0.0_f64; n_rows];
                for r in 0..n_rows {
                    let row = &x_f64[r * N_COLS..(r + 1) * N_COLS];
                    oracle[r] = oracle_eval_ensemble_row(&ens, row, true)[0];
                }

                let rv32 = RowMajorView::try_new(&x_f32, n_rows, N_COLS).unwrap();
                let mut seq = vec![0.0_f64; n_rows];
                let mut t1 = vec![0.0_f64; n_rows];
                let mut t4 = vec![0.0_f64; n_rows];
                ens.predict_row_major_f32_seq_into(rv32, true, &mut seq)
                    .unwrap();
                ens.predict_row_major_f32_into(rv32, true, &mut t1, &pool1)
                    .unwrap();
                ens.predict_row_major_f32_into(rv32, true, &mut t4, &pool4)
                    .unwrap();

                assert_bits_eq(&seq, &oracle, "adversarial f32 seq vs oracle");
                assert_bits_eq(&t1, &oracle, "adversarial f32 1T vs oracle");
                assert_bits_eq(&t4, &oracle, "adversarial f32 NT vs oracle");
            }
        }
    }
}

/// Verifies `0`-ULP parity (`single == seq == 1T == 4T == 14T`) across all 6 `RowBlockView`
/// variants + strided `ColMajor` (`±inf` in padding), multi-output `K = 1, 4`, all post-transforms,
/// depths `0..=12`, and non-tile-aligned batch sizes including `B = 1, 63, 64, 65, 95, 96, 97,
/// 1000, 10003`.
#[test]
fn large_batch_all_layouts_sizes_depths_multi_output_and_threads_zero_ulp() {
    let _guard = shared_test_guard();
    let mut rng = Xoshiro256PlusPlus::from_seed(0x000C_AFEB_EEF1_0003_u64);
    const N_COLS: usize = 12;
    let thresholds: Vec<f64> = vec![
        -3.5,
        -1.0,
        -1.0e-7,
        -0.0,
        0.0,
        1.0e-7,
        0.5,
        1.25,
        3.5,
        f64::INFINITY,
    ];

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
    let pool14 = ThreadPool::new(if cfg!(miri) { 3 } else { 14 }).unwrap();

    // Build K=1 and K=4 ensembles spanning depths 0..=12 with LE, LT, MIXED, and mixed default_left.
    let depths: &[usize] = if cfg!(miri) {
        &[0, 1, 2, 4, 6, 7, 9, 12]
    } else {
        &[
            0, 1, 2, 3, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 8, 9, 10, 11, 12, 6, 5, 4,
        ]
    };
    let cmps = [CmpMode::Le, CmpMode::Lt, CmpMode::Mixed];
    let defs = [DefaultDir::AllLeft, DefaultDir::AllRight, DefaultDir::Mixed];

    let build_ens = |rng: &mut Xoshiro256PlusPlus, k: usize, post: PostTransform| {
        let mut trees = Vec::new();
        for (i, &d) in depths.iter().enumerate() {
            trees.push(build_numerical_tree(
                rng,
                N_COLS,
                d,
                cmps[i % cmps.len()],
                defs[(i / 3) % defs.len()],
                (i & 1) == 1,
                &thresholds,
                0.25,
            ));
        }
        while !trees.len().is_multiple_of(k) {
            trees.push(build_numerical_tree(
                rng,
                N_COLS,
                6,
                CmpMode::Mixed,
                DefaultDir::Mixed,
                false,
                &thresholds,
                0.25,
            ));
        }
        let base_scores: Vec<f64> = (0..k).map(|c| -0.3 + 0.2 * (c as f64)).collect();
        TreeEnsemble::try_new(N_COLS, base_scores, post, trees).unwrap()
    };

    let configs: Vec<(TreeEnsemble, bool, &str)> = if cfg!(miri) {
        vec![
            (
                build_ens(&mut rng, 1, PostTransform::Identity),
                false,
                "K=1 Identity",
            ),
            (
                build_ens(&mut rng, 1, PostTransform::Sigmoid),
                false,
                "K=1 Sigmoid",
            ),
            (
                build_ens(&mut rng, 4, PostTransform::Softmax),
                false,
                "K=4 Softmax",
            ),
            (
                build_ens(&mut rng, 4, PostTransform::Softmax),
                true,
                "K=4 RawMargin",
            ),
        ]
    } else {
        vec![
            (
                build_ens(&mut rng, 1, PostTransform::Identity),
                false,
                "K=1 Identity",
            ),
            (
                build_ens(&mut rng, 1, PostTransform::Sigmoid),
                false,
                "K=1 Sigmoid",
            ),
            (build_ens(&mut rng, 1, PostTransform::Exp), false, "K=1 Exp"),
            (
                build_ens(&mut rng, 4, PostTransform::Softmax),
                false,
                "K=4 Softmax",
            ),
            (
                build_ens(&mut rng, 4, PostTransform::Softmax),
                true,
                "K=4 RawMargin",
            ),
        ]
    };

    // Non-tile-aligned batch sizes exercising pointer-only, R2 min-tile crossovers (16, 24, 32,
    // 48), ColMajor tiered stack buffers (16, 64, 512), 1x/4x/8x/16x AVX2 tails, 2D sub-tiles,
    // guided dynamic chunks, and large-batch scaling.
    let batch_sizes: &[usize] = if cfg!(miri) {
        &[1, 7, 16, 17, 32, 35, 65]
    } else {
        &[
            1, 7, 8, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 96, 97, 512, 1000,
            5000, 10003,
        ]
    };

    let max_b = *batch_sizes.iter().max().unwrap();
    let mut x_f32_full = vec![0.0_f32; max_b * N_COLS];
    for r in 0..max_b {
        for c in 0..N_COLS {
            let u = rng.next_u64();
            x_f32_full[r * N_COLS + c] = if (u & 31) == 0 {
                f32::NAN
            } else if (u & 63) == 1 {
                -0.0_f32
            } else if (u & 63) == 2 {
                0.0_f32
            } else {
                ((rng.next_f64() - 0.5) * 8.0) as f32
            };
        }
    }
    let x_f64_full: Vec<f64> = x_f32_full.iter().map(|&v| f64::from(v)).collect();

    for (ens, raw_margin, cfg_label) in &configs {
        let k = ens.num_outputs();
        let uses_exp = !*raw_margin && ens.post_transform() != PostTransform::Identity;
        for &b in batch_sizes {
            let x32 = &x_f32_full[..b * N_COLS];
            let x64 = &x_f64_full[..b * N_COLS];

            // Independent oracle + single-row API parity check (spot-check all rows for B <= 1000,
            // plus full oracle for all rows!).
            let mut oracle = vec![0.0_f64; b * k];
            let mut single_out = vec![0.0_f64; k];
            for r in 0..b {
                let row64 = &x64[r * N_COLS..(r + 1) * N_COLS];
                let expected = oracle_eval_ensemble_row(ens, row64, *raw_margin);
                oracle[r * k..(r + 1) * k].copy_from_slice(&expected);
                if b <= 1000 || r < 32 || r + 32 >= b {
                    let row32 = &x32[r * N_COLS..(r + 1) * N_COLS];
                    if *raw_margin {
                        ens.predict_row_raw_f32_into(row32, &mut single_out)
                            .unwrap();
                    } else {
                        ens.predict_row_f32_into(row32, &mut single_out).unwrap();
                    }
                    assert_pred_eq(
                        &single_out,
                        &expected,
                        uses_exp,
                        &format!("{cfg_label} B={b} single"),
                    );
                }
            }

            // Build all 6 RowBlockView layouts + strided ColMajor with ±inf padding.
            let rm32 = RowMajorView::try_new(x32, b, N_COLS).unwrap();
            let rm64 = RowMajorView::try_new(x64, b, N_COLS).unwrap();

            let cm32_contig_buf = to_col_major(x32, b, N_COLS, b, 0.0_f32);
            let cm32_contig = ColMajorView::try_new(&cm32_contig_buf, b, N_COLS).unwrap();
            let cm64_contig_buf = to_col_major(x64, b, N_COLS, b, 0.0_f64);
            let cm64_contig = ColMajorView::try_new(&cm64_contig_buf, b, N_COLS).unwrap();

            let stride = b + 7;
            let cm32_strided_buf = to_col_major(x32, b, N_COLS, stride, f32::INFINITY);
            let cm32_strided =
                ColMajorView::try_new_strided(&cm32_strided_buf, b, N_COLS, stride).unwrap();
            let cm64_strided_buf = to_col_major(x64, b, N_COLS, stride, f64::NEG_INFINITY);
            let cm64_strided =
                ColMajorView::try_new_strided(&cm64_strided_buf, b, N_COLS, stride).unwrap();

            let (ind32, idx32, val32) = to_csr_f32(x32, b, N_COLS);
            let csr32 = CsrView::try_new(b, N_COLS, &ind32, &idx32, &val32).unwrap();
            let (ind64, idx64, val64) = to_csr_f64(x64, b, N_COLS);
            let csr64 = CsrView::try_new(b, N_COLS, &ind64, &idx64, &val64).unwrap();

            let views: Vec<(&str, RowBlockView<'_>)> = if b > 1000 && k > 1 {
                // Keep large B=10003 multi-output test fast while still checking all dense/strided
                // layouts on B=10003 for K=1 and all layouts on B <= 1000.
                vec![
                    ("RowMajorF32", RowBlockView::from(rm32)),
                    ("RowMajorF64", RowBlockView::from(rm64)),
                    ("ColMajorF32-strided", RowBlockView::from(cm32_strided)),
                ]
            } else {
                vec![
                    ("RowMajorF32", RowBlockView::from(rm32)),
                    ("RowMajorF64", RowBlockView::from(rm64)),
                    ("ColMajorF32", RowBlockView::from(cm32_contig)),
                    ("ColMajorF64", RowBlockView::from(cm64_contig)),
                    ("ColMajorF32-strided", RowBlockView::from(cm32_strided)),
                    ("ColMajorF64-strided", RowBlockView::from(cm64_strided)),
                    ("CsrF32", RowBlockView::from(csr32)),
                    ("CsrF64", RowBlockView::from(csr64)),
                ]
            };

            let mut out_seq = vec![0.0_f64; b * k];
            let mut out_1t = vec![0.0_f64; b * k];
            let mut out_4t = vec![0.0_f64; b * k];
            let mut out_14t = vec![0.0_f64; b * k];

            for (v_name, view) in views {
                ens.predict_block_seq_into(view, *raw_margin, &mut out_seq)
                    .unwrap();
                ens.predict_block_into(view, *raw_margin, &mut out_1t, &pool1)
                    .unwrap();
                ens.predict_block_into(view, *raw_margin, &mut out_4t, &pool4)
                    .unwrap();
                ens.predict_block_into(view, *raw_margin, &mut out_14t, &pool14)
                    .unwrap();

                assert_pred_eq(
                    &out_seq,
                    &oracle,
                    uses_exp,
                    &format!("{cfg_label} B={b} {v_name} seq"),
                );
                assert_bits_eq(
                    &out_1t,
                    &out_seq,
                    &format!("{cfg_label} B={b} {v_name} 1T == seq"),
                );
                assert_bits_eq(
                    &out_4t,
                    &out_seq,
                    &format!("{cfg_label} B={b} {v_name} 4T == seq"),
                );
                assert_bits_eq(
                    &out_14t,
                    &out_seq,
                    &format!("{cfg_label} B={b} {v_name} 14T == seq"),
                );
            }
        }
    }
}

/// Verifies deterministic earliest-row error reporting (`±inf` and fractional categorical values)
/// under guided dynamic parallel chunking across `seq`, `1T`, `4T`, and `14T`.
#[test]
fn large_batch_guided_dynamic_earliest_error_determinism() {
    let _guard = shared_test_guard();
    const N_COLS: usize = 6;
    let n_rows: usize = if cfg!(miri) { 97 } else { 5003 };
    let mut x = vec![1.0_f32; n_rows * N_COLS];

    // Place fractional categorical errors at two distinct rows across different guided chunks.
    let early_row = n_rows / 3 + 5;
    let late_row = (2 * n_rows) / 3 + 11;
    x[early_row * N_COLS + 2] = 2.5_f32;
    x[late_row * N_COLS + 2] = 7.25_f32;

    let cat_tree = FlatTree::try_new(
        N_COLS,
        &[
            TreeNode::categorical_split(2, 0, 1, 1, 2, true, 0),
            TreeNode::leaf(0.5, 0, 1),
            TreeNode::leaf(-0.5, 1, 1),
        ],
        None,
        vec![0b1010_u64],
    )
    .unwrap();
    let num_tree = FlatTree::try_new(
        N_COLS,
        &[
            TreeNode::numerical_split(0, 0.5, 1, 2, true, 0),
            TreeNode::leaf(0.1, 0, 1),
            TreeNode::leaf(0.2, 1, 1),
        ],
        None,
        Vec::new(),
    )
    .unwrap();
    let ens = TreeEnsemble::try_new(
        N_COLS,
        vec![0.0],
        PostTransform::Identity,
        vec![num_tree, cat_tree],
    )
    .unwrap();

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
    let pool14 = ThreadPool::new(if cfg!(miri) { 3 } else { 14 }).unwrap();
    let view = RowBlockView::from(RowMajorView::try_new(&x, n_rows, N_COLS).unwrap());

    let mut out = vec![0.0_f64; n_rows];
    let err_seq = ens
        .predict_block_seq_into(view, false, &mut out)
        .unwrap_err();
    let err_1t = ens
        .predict_block_into(view, false, &mut out, &pool1)
        .unwrap_err();
    let err_4t = ens
        .predict_block_into(view, false, &mut out, &pool4)
        .unwrap_err();
    let err_14t = ens
        .predict_block_into(view, false, &mut out, &pool14)
        .unwrap_err();

    let expected_sub = format!("at row {early_row}");
    for err in [&err_seq, &err_1t, &err_4t, &err_14t] {
        match err {
            ArborError::InvalidData { reason, .. } => {
                assert!(
                    reason.contains(&expected_sub),
                    "expected earliest row {early_row}, got: {reason}"
                );
            }
            other => panic!("expected InvalidData, got {other:?}"),
        }
    }

    // Also verify `±inf` earliest `(row, col)` across guided dynamic threads.
    let mut x_inf = vec![0.0_f32; n_rows * N_COLS];
    let inf_early_row = n_rows / 4 + 3;
    let inf_early_col = 4usize;
    let inf_late_row = (3 * n_rows) / 4 + 1;
    x_inf[inf_early_row * N_COLS + inf_early_col] = f32::NEG_INFINITY;
    x_inf[inf_late_row * N_COLS + 1] = f32::INFINITY;
    let expected_idx = inf_early_row * N_COLS + inf_early_col;
    let inf_view = RowBlockView::from(RowMajorView::try_new(&x_inf, n_rows, N_COLS).unwrap());

    for err in [
        ens.predict_block_seq_into(inf_view, false, &mut out)
            .unwrap_err(),
        ens.predict_block_into(inf_view, false, &mut out, &pool1)
            .unwrap_err(),
        ens.predict_block_into(inf_view, false, &mut out, &pool4)
            .unwrap_err(),
        ens.predict_block_into(inf_view, false, &mut out, &pool14)
            .unwrap_err(),
    ] {
        match err {
            ArborError::InvalidFloat { index, value, .. } => {
                assert_eq!(index, expected_idx);
                assert!(value.is_infinite() && value.is_sign_negative());
            }
            other => panic!("expected InvalidFloat, got {other:?}"),
        }
    }
}

/// Builds a pure-numerical [`FlatTree`] with an exact controllable number of continuing depth-6
/// frontier slots (`continuing_slots in 1..=64`) and tail depth `tail_extra_depth >= 1` (yielding
/// total `max_depth = 6 + tail_extra_depth`, including `> 255` when `tail_extra_depth >= 250`).
///
/// When `all_neg_zero_leaves` is `true`, every leaf (both shallow `d <= 6` and deep `d > 6`) has
/// value `-0.0` so any spurious `+0.0` accumulator addition flips the IEEE-754 sign bit.
#[allow(clippy::too_many_arguments)]
fn build_controlled_frontier_hybrid_tree(
    rng: &mut Xoshiro256PlusPlus,
    n_features: usize,
    continuing_slots: usize,
    tail_extra_depth: usize,
    cmp: CmpMode,
    def: DefaultDir,
    thresholds: &[f64],
    all_neg_zero_leaves: bool,
) -> FlatTree {
    assert!((1..=64).contains(&continuing_slots));
    assert!(tail_extra_depth >= 1);

    struct BuilderNode {
        is_leaf: bool,
        feature: u32,
        threshold: f64,
        default_left: bool,
        strict_lt: bool,
        left: usize,
        right: usize,
        leaf_value: f64,
        depth: usize,
    }

    let next_split = |rng: &mut Xoshiro256PlusPlus, sc: &mut usize| -> (u32, f64, bool, bool) {
        let feat = ((rng.next_u64() as usize) % n_features) as u32;
        let threshold = thresholds[(rng.next_u64() as usize) % thresholds.len()];
        let dl = match def {
            DefaultDir::AllLeft => true,
            DefaultDir::AllRight => false,
            DefaultDir::Mixed => (rng.next_u64() & 1) == 0,
        };
        let lt = match cmp {
            CmpMode::Le => false,
            CmpMode::Lt => true,
            CmpMode::Mixed => (*sc & 1) == 0,
        };
        *sc += 1;
        (feat, threshold, dl, lt)
    };

    let next_leaf_val = |rng: &mut Xoshiro256PlusPlus| -> f64 {
        if all_neg_zero_leaves {
            -0.0
        } else {
            (rng.next_f64() - 0.5) * 0.5
        }
    };

    let mut split_counter = 0usize;
    // Build complete binary top of depth 6: internal nodes at 0..63, depth-6 frontier at 63..127.
    let mut nodes = Vec::with_capacity(256);
    for idx in 0..63usize {
        let d = (usize::BITS - (idx + 1).leading_zeros() - 1) as usize;
        let (feat, threshold, dl, lt) = next_split(rng, &mut split_counter);
        nodes.push(BuilderNode {
            is_leaf: false,
            feature: feat,
            threshold,
            default_left: dl,
            strict_lt: lt,
            left: 2 * idx + 1,
            right: 2 * idx + 2,
            leaf_value: 0.0,
            depth: d,
        });
    }
    for _ in 0..64usize {
        let lv = next_leaf_val(rng);
        nodes.push(BuilderNode {
            is_leaf: true,
            feature: 0,
            threshold: 0.0,
            default_left: true,
            strict_lt: false,
            left: 0,
            right: 0,
            leaf_value: lv,
            depth: 6,
        });
    }

    // Deterministically spread `continuing_slots` across `0..64` so both continuing and
    // early-terminated slots are interleaved across the depth-6 frontier.
    let mut chosen = [false; 64];
    for k in 0..continuing_slots {
        let slot = (k * 37 + 11) & 63;
        chosen[slot] = true;
    }

    for (slot, &is_cont) in chosen.iter().enumerate() {
        if !is_cont {
            continue;
        }
        let mut cur = 63 + slot;
        // First selected slot grows all the way to `6 + tail_extra_depth`; other continuing slots
        // grow `1..=min(tail_extra_depth, 6)` extra levels to exercise staggered leaf depths in
        // 8-row/4-row lockstep continuation.
        let extra = if slot == ((11) & 63) {
            tail_extra_depth
        } else {
            1 + (slot % tail_extra_depth.min(6))
        };
        for step in 0..extra {
            let cur_depth = 6 + step;
            let left = nodes.len();
            let right = left + 1;
            let (feat, threshold, dl, lt) = next_split(rng, &mut split_counter);
            nodes[cur].is_leaf = false;
            nodes[cur].feature = feat;
            nodes[cur].threshold = threshold;
            nodes[cur].default_left = dl;
            nodes[cur].strict_lt = lt;
            nodes[cur].left = left;
            nodes[cur].right = right;
            for _ in 0..2 {
                let lv = next_leaf_val(rng);
                nodes.push(BuilderNode {
                    is_leaf: true,
                    feature: 0,
                    threshold: 0.0,
                    default_left: true,
                    strict_lt: false,
                    left: 0,
                    right: 0,
                    leaf_value: lv,
                    depth: cur_depth + 1,
                });
            }
            cur = if (step & 1) == 0 { left } else { right };
        }
    }

    let mut leaf_id = 0u32;
    let flat: Vec<TreeNode> = nodes
        .iter()
        .map(|n| {
            let d_u8 = n.depth.min(usize::from(u8::MAX)) as u8;
            if n.is_leaf {
                let id = leaf_id;
                leaf_id += 1;
                TreeNode::leaf(n.leaf_value, id, d_u8)
            } else {
                TreeNode::numerical_split_with_flags(
                    n.feature,
                    n.threshold,
                    n.left as u32,
                    n.right as u32,
                    n.default_left,
                    n.strict_lt,
                    false,
                    d_u8,
                )
            }
        })
        .collect();
    FlatTree::try_new(n_features, &flat, None, Vec::new()).unwrap()
}

/// Verifies `0`-ULP parity (`single == seq == 1T == 4T == 14T`) across all 3 Top-6 Hybrid
/// frontier regimes (`64/64` complete, `48..63` high-density RF/ET, `1..47` sparse + `d = 260`
/// exceeding `u8::MAX`), `-0.0` sign-bit preservation on `RowMajorF32` and `ColMajorF32` (packed &
/// strided), narrow (`32`), boundary (`64`), and wide (`68`) `ColMajorView<f32|f64>`, and `Csr`.
#[test]
fn large_batch_deep_hybrid_three_frontier_regimes_neg_zero_and_col_major_f32_zero_ulp() {
    let _guard = shared_test_guard();
    let mut rng = Xoshiro256PlusPlus::from_seed(0x00A3_D12F_32C0_0105_u64);
    let thresholds: Vec<f64> = vec![
        -2.5,
        -0.75,
        -f64::from(f32::MIN_POSITIVE),
        -0.0,
        0.0,
        f64::from(f32::from_bits(1)),
        0.25,
        1.5,
        3.0,
        f64::INFINITY,
    ];

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
    let pool14 = ThreadPool::new(if cfg!(miri) { 3 } else { 14 }).unwrap();

    // 1. IEEE-754 `-0.0` sign-bit preservation across all 3 hybrid frontier regimes on f32 AVX2
    //    (RowMajorF32 + packed & strided ColMajorF32).
    {
        const NZ_COLS: usize = 8;
        let nz_trees = vec![
            build_controlled_frontier_hybrid_tree(
                &mut rng,
                NZ_COLS,
                64,
                6,
                CmpMode::Le,
                DefaultDir::AllLeft,
                &thresholds,
                true,
            ),
            build_controlled_frontier_hybrid_tree(
                &mut rng,
                NZ_COLS,
                56,
                6,
                CmpMode::Lt,
                DefaultDir::Mixed,
                &thresholds,
                true,
            ),
            build_controlled_frontier_hybrid_tree(
                &mut rng,
                NZ_COLS,
                7,
                8,
                CmpMode::Mixed,
                DefaultDir::AllRight,
                &thresholds,
                true,
            ),
        ];
        let nz_ens =
            TreeEnsemble::try_new(NZ_COLS, vec![-0.0], PostTransform::Identity, nz_trees).unwrap();
        let nz_batches: &[usize] = if cfg!(miri) {
            &[1, 16, 35]
        } else {
            &[1, 8, 16, 32, 48, 64, 97, 520]
        };
        let max_nz = *nz_batches.iter().max().unwrap();
        let mut x_nz = vec![0.0_f32; max_nz * NZ_COLS];
        for (i, v) in x_nz.iter_mut().enumerate() {
            *v = match i % 7 {
                0 => f32::NAN,
                1 => -0.0_f32,
                2 => 0.0_f32,
                3 => f32::from_bits(1),
                _ => ((rng.next_f64() - 0.5) * 6.0) as f32,
            };
        }
        for &b in nz_batches {
            let x_sub = &x_nz[..b * NZ_COLS];
            let rm = RowMajorView::try_new(x_sub, b, NZ_COLS).unwrap();
            let cm_buf = to_col_major(x_sub, b, NZ_COLS, b + 5, f32::NEG_INFINITY);
            let cm = ColMajorView::try_new_strided(&cm_buf, b, NZ_COLS, b + 5).unwrap();

            let mut out_rm = vec![0.0_f64; b];
            let mut out_cm_seq = vec![0.0_f64; b];
            let mut out_cm_nt = vec![0.0_f64; b];
            nz_ens
                .predict_row_major_f32_seq_into(rm, true, &mut out_rm)
                .unwrap();
            nz_ens
                .predict_col_major_f32_seq_into(cm, true, &mut out_cm_seq)
                .unwrap();
            nz_ens
                .predict_block_into(RowBlockView::from(cm), true, &mut out_cm_nt, &pool4)
                .unwrap();

            for r in 0..b {
                assert_eq!(
                    out_rm[r].to_bits(),
                    (-0.0_f64).to_bits(),
                    "RowMajorF32 -0.0 sign bit lost at B={b} row={r}"
                );
                assert_eq!(
                    out_cm_seq[r].to_bits(),
                    (-0.0_f64).to_bits(),
                    "ColMajorF32 seq -0.0 sign bit lost at B={b} row={r}"
                );
                assert_eq!(
                    out_cm_nt[r].to_bits(),
                    (-0.0_f64).to_bits(),
                    "ColMajorF32 NT -0.0 sign bit lost at B={b} row={r}"
                );
            }
        }
    }

    // 2. Full differential oracle across feature widths {32 (narrow ColMajor L2 stripe),
    //    64 (ColMajor max transpose boundary), 68 (wide ColMajor fallback)} and K in {1, 4}.
    let col_widths: &[usize] = if cfg!(miri) { &[12, 20] } else { &[32, 64, 68] };
    let batch_sizes: &[usize] = if cfg!(miri) {
        &[1, 16, 33]
    } else {
        &[1, 7, 8, 16, 32, 48, 64, 96, 504, 512, 2503]
    };

    for &n_cols in col_widths {
        let frontier_specs: &[(usize, usize, CmpMode, DefaultDir)] = if cfg!(miri) {
            &[
                (64, 4, CmpMode::Le, DefaultDir::AllLeft),
                (52, 5, CmpMode::Lt, DefaultDir::Mixed),
                (5, 6, CmpMode::Mixed, DefaultDir::AllRight),
            ]
        } else {
            &[
                (64, 6, CmpMode::Le, DefaultDir::AllLeft),
                (64, 8, CmpMode::Lt, DefaultDir::Mixed),
                (63, 6, CmpMode::Mixed, DefaultDir::Mixed),
                (56, 7, CmpMode::Le, DefaultDir::AllRight),
                (48, 9, CmpMode::Lt, DefaultDir::AllLeft),
                (47, 6, CmpMode::Mixed, DefaultDir::Mixed),
                (19, 10, CmpMode::Le, DefaultDir::Mixed),
                (1, 14, CmpMode::Lt, DefaultDir::AllRight),
                // Guard depth > u8::MAX (6 + 254 = 260) against u8 depth truncation!
                (3, 254, CmpMode::Mixed, DefaultDir::Mixed),
            ]
        };

        for k in [1usize, 4usize] {
            let mut trees = Vec::new();
            // Interleave shallow (d = 0, 3, 5, 6) and deep hybrid trees within 8-tree AVX2 and
            // 4-tree general batches.
            trees.push(FlatTree::try_stump(n_cols, -0.125, None).unwrap());
            trees.push(build_numerical_tree(
                &mut rng,
                n_cols,
                5,
                CmpMode::Le,
                DefaultDir::Mixed,
                false,
                &thresholds,
                0.3,
            ));
            for &(ones, extra_d, cmp, def) in frontier_specs {
                trees.push(build_controlled_frontier_hybrid_tree(
                    &mut rng,
                    n_cols,
                    ones,
                    extra_d,
                    cmp,
                    def,
                    &thresholds,
                    false,
                ));
                trees.push(build_numerical_tree(
                    &mut rng,
                    n_cols,
                    6,
                    cmp,
                    def,
                    true,
                    &thresholds,
                    0.3,
                ));
            }
            while !trees.len().is_multiple_of(k) {
                trees.push(build_controlled_frontier_hybrid_tree(
                    &mut rng,
                    n_cols,
                    55,
                    6,
                    CmpMode::Mixed,
                    DefaultDir::Mixed,
                    &thresholds,
                    false,
                ));
            }
            let post = if k == 1 {
                PostTransform::Identity
            } else {
                PostTransform::Softmax
            };
            let base_scores: Vec<f64> = (0..k).map(|c| 0.1 * (c as f64) - 0.15).collect();
            let ens = TreeEnsemble::try_new(n_cols, base_scores, post, trees).unwrap();
            let uses_exp = post != PostTransform::Identity;

            let max_b = *batch_sizes.iter().max().unwrap();
            let mut x_f32 = vec![0.0_f32; max_b * n_cols];
            for v in &mut x_f32 {
                let u = rng.next_u64();
                *v = if (u & 15) == 0 {
                    f32::NAN
                } else if (u & 31) == 1 {
                    -0.0_f32
                } else if (u & 31) == 2 {
                    f32::from_bits(1)
                } else {
                    ((rng.next_f64() - 0.5) * 6.0) as f32
                };
            }
            let x_f64: Vec<f64> = x_f32.iter().map(|&v| f64::from(v)).collect();

            for &b in batch_sizes {
                let x32 = &x_f32[..b * n_cols];
                let x64 = &x_f64[..b * n_cols];

                let mut oracle = vec![0.0_f64; b * k];
                for r in 0..b {
                    let row = &x64[r * n_cols..(r + 1) * n_cols];
                    let exp_row = oracle_eval_ensemble_row(&ens, row, false);
                    oracle[r * k..(r + 1) * k].copy_from_slice(&exp_row);
                }

                let rm32 = RowMajorView::try_new(x32, b, n_cols).unwrap();
                let rm64 = RowMajorView::try_new(x64, b, n_cols).unwrap();
                let cm32_buf = to_col_major(x32, b, n_cols, b, 0.0_f32);
                let cm32 = ColMajorView::try_new(&cm32_buf, b, n_cols).unwrap();
                let stride = b + 9;
                let cm32_s_buf = to_col_major(x32, b, n_cols, stride, f32::INFINITY);
                let cm32_s = ColMajorView::try_new_strided(&cm32_s_buf, b, n_cols, stride).unwrap();
                let cm64_s_buf = to_col_major(x64, b, n_cols, stride, f64::NEG_INFINITY);
                let cm64_s = ColMajorView::try_new_strided(&cm64_s_buf, b, n_cols, stride).unwrap();
                let (ind32, idx32, val32) = to_csr_f32(x32, b, n_cols);
                let csr32 = CsrView::try_new(b, n_cols, &ind32, &idx32, &val32).unwrap();

                let mut out_seq = vec![0.0_f64; b * k];
                let mut out_1t = vec![0.0_f64; b * k];
                let mut out_4t = vec![0.0_f64; b * k];
                let mut out_14t = vec![0.0_f64; b * k];

                for (v_name, view) in [
                    ("RowMajorF32", RowBlockView::from(rm32)),
                    ("RowMajorF64", RowBlockView::from(rm64)),
                    ("ColMajorF32-packed", RowBlockView::from(cm32)),
                    ("ColMajorF32-strided", RowBlockView::from(cm32_s)),
                    ("ColMajorF64-strided", RowBlockView::from(cm64_s)),
                    ("CsrF32", RowBlockView::from(csr32)),
                ] {
                    ens.predict_block_seq_into(view, false, &mut out_seq)
                        .unwrap();
                    ens.predict_block_into(view, false, &mut out_1t, &pool1)
                        .unwrap();
                    ens.predict_block_into(view, false, &mut out_4t, &pool4)
                        .unwrap();
                    ens.predict_block_into(view, false, &mut out_14t, &pool14)
                        .unwrap();

                    let tag = format!("cols={n_cols} K={k} B={b} {v_name}");
                    assert_pred_eq(&out_seq, &oracle, uses_exp, &format!("{tag} seq"));
                    assert_pred_eq(&out_1t, &oracle, uses_exp, &format!("{tag} 1T"));
                    assert_pred_eq(&out_4t, &oracle, uses_exp, &format!("{tag} 4T"));
                    assert_pred_eq(&out_14t, &oracle, uses_exp, &format!("{tag} 14T"));
                }
            }
        }
    }
}

/// Verifies strictly zero heap allocations (`CountingAllocator == 0`) across sequential and
/// parallel (`1T`, `4T`) batch inference covering AVX2 Top-6 + Spill (`d > 6` dense, high-density,
/// and sparse frontiers), native `f32`/`f64` stack-transposed `ColMajorView` (micro, medium, and
/// L2-striped batches), wide `ColMajorView`, and `CsrView`.
#[cfg(not(miri))]
#[test]
fn large_batch_deep_hybrid_and_col_major_zero_alloc_gate() {
    let _exclusive = counting_alloc::exclusive_guard();
    let mut rng = Xoshiro256PlusPlus::from_seed(0x00A3_0A11_0C00_0001_u64);
    let thresholds = [-1.5, -0.25, 0.0, 0.5, 1.75, f64::INFINITY];

    let build_mixed_deep_trees = |rng: &mut Xoshiro256PlusPlus, n_cols: usize| -> Vec<FlatTree> {
        vec![
            FlatTree::try_stump(n_cols, 0.05, None).unwrap(),
            build_numerical_tree(
                rng,
                n_cols,
                4,
                CmpMode::Le,
                DefaultDir::AllLeft,
                false,
                &thresholds,
                0.25,
            ),
            build_numerical_tree(
                rng,
                n_cols,
                6,
                CmpMode::Mixed,
                DefaultDir::Mixed,
                true,
                &thresholds,
                0.25,
            ),
            build_controlled_frontier_hybrid_tree(
                rng,
                n_cols,
                64,
                6,
                CmpMode::Le,
                DefaultDir::AllLeft,
                &thresholds,
                false,
            ),
            build_controlled_frontier_hybrid_tree(
                rng,
                n_cols,
                56,
                6,
                CmpMode::Lt,
                DefaultDir::Mixed,
                &thresholds,
                false,
            ),
            build_controlled_frontier_hybrid_tree(
                rng,
                n_cols,
                9,
                8,
                CmpMode::Mixed,
                DefaultDir::AllRight,
                &thresholds,
                false,
            ),
            build_numerical_tree(
                rng,
                n_cols,
                6,
                CmpMode::Lt,
                DefaultDir::AllLeft,
                false,
                &thresholds,
                0.25,
            ),
            build_controlled_frontier_hybrid_tree(
                rng,
                n_cols,
                52,
                6,
                CmpMode::Le,
                DefaultDir::Mixed,
                &thresholds,
                false,
            ),
            build_controlled_frontier_hybrid_tree(
                rng,
                n_cols,
                64,
                5,
                CmpMode::Mixed,
                DefaultDir::Mixed,
                &thresholds,
                false,
            ),
            build_numerical_tree(
                rng,
                n_cols,
                5,
                CmpMode::Le,
                DefaultDir::Mixed,
                false,
                &thresholds,
                0.25,
            ),
            build_controlled_frontier_hybrid_tree(
                rng,
                n_cols,
                4,
                10,
                CmpMode::Le,
                DefaultDir::AllLeft,
                &thresholds,
                false,
            ),
            build_numerical_tree(
                rng,
                n_cols,
                6,
                CmpMode::Mixed,
                DefaultDir::AllRight,
                true,
                &thresholds,
                0.25,
            ),
        ]
    };

    const COLS_NARROW: usize = 32;
    const COLS_WIDE: usize = 68;
    const MAX_B: usize = 2500;

    let ens_k1 = TreeEnsemble::try_new(
        COLS_NARROW,
        vec![0.1],
        PostTransform::Identity,
        build_mixed_deep_trees(&mut rng, COLS_NARROW),
    )
    .unwrap();
    let ens_k4 = TreeEnsemble::try_new(
        COLS_NARROW,
        vec![0.1, -0.1, 0.05, 0.2],
        PostTransform::Softmax,
        build_mixed_deep_trees(&mut rng, COLS_NARROW),
    )
    .unwrap();
    let ens_wide = TreeEnsemble::try_new(
        COLS_WIDE,
        vec![-0.05],
        PostTransform::Sigmoid,
        build_mixed_deep_trees(&mut rng, COLS_WIDE),
    )
    .unwrap();

    let mut x32 = vec![0.0_f32; MAX_B * COLS_NARROW];
    for v in &mut x32 {
        *v = if (rng.next_u64() & 15) == 0 {
            f32::NAN
        } else {
            ((rng.next_f64() - 0.5) * 4.0) as f32
        };
    }
    let x64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();
    let cm32_strided = to_col_major(&x32, MAX_B, COLS_NARROW, MAX_B + 11, f32::INFINITY);
    let cm64_strided = to_col_major(&x64, MAX_B, COLS_NARROW, MAX_B + 11, f64::NEG_INFINITY);
    let (csr_ind, csr_idx, csr_val) = to_csr_f32(&x32, MAX_B, COLS_NARROW);

    let mut x32_wide = vec![0.25_f32; MAX_B * COLS_WIDE];
    for (i, v) in x32_wide.iter_mut().enumerate() {
        if i % 19 == 0 {
            *v = f32::NAN;
        }
    }
    let cm32_wide_buf = to_col_major(&x32_wide, MAX_B, COLS_WIDE, MAX_B + 5, f32::NEG_INFINITY);

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    // Warm worker thread TLS outside the zero-allocation window.
    pool1.broadcast(|_, _| {});
    pool4.broadcast(|_, _| {});

    let mut out_k1 = vec![0.0_f64; MAX_B];
    let mut out_k4 = vec![0.0_f64; MAX_B * 4];

    let csr_full = CsrView::try_new(MAX_B, COLS_NARROW, &csr_ind, &csr_idx, &csr_val).unwrap();
    let cm_wide_full =
        ColMajorView::try_new_strided(&cm32_wide_buf, MAX_B, COLS_WIDE, MAX_B + 5).unwrap();

    counting_alloc::reset_and_start();

    for &b in &[1usize, 8, 16, 32, 48, 64, 96, 512, MAX_B] {
        let rm32 = RowMajorView::try_new(&x32[..b * COLS_NARROW], b, COLS_NARROW).unwrap();
        let rm64 = RowMajorView::try_new(&x64[..b * COLS_NARROW], b, COLS_NARROW).unwrap();
        let cm32 =
            ColMajorView::try_new_strided(&cm32_strided, b, COLS_NARROW, MAX_B + 11).unwrap();
        let cm64 =
            ColMajorView::try_new_strided(&cm64_strided, b, COLS_NARROW, MAX_B + 11).unwrap();

        ens_k1
            .predict_row_major_f32_seq_into(rm32, false, &mut out_k1[..b])
            .unwrap();
        ens_k1
            .predict_row_major_f32_into(rm32, false, &mut out_k1[..b], &pool4)
            .unwrap();
        ens_k1
            .predict_row_major_f64_into(rm64, false, &mut out_k1[..b], &pool4)
            .unwrap();
        ens_k1
            .predict_col_major_f32_seq_into(cm32, false, &mut out_k1[..b])
            .unwrap();
        ens_k1
            .predict_block_into(RowBlockView::from(cm32), false, &mut out_k1[..b], &pool1)
            .unwrap();
        ens_k1
            .predict_block_into(RowBlockView::from(cm32), false, &mut out_k1[..b], &pool4)
            .unwrap();
        ens_k1
            .predict_block_into(RowBlockView::from(cm64), false, &mut out_k1[..b], &pool4)
            .unwrap();

        ens_k4
            .predict_block_seq_into(RowBlockView::from(cm32), false, &mut out_k4[..b * 4])
            .unwrap();
        ens_k4
            .predict_block_into(
                RowBlockView::from(cm32),
                false,
                &mut out_k4[..b * 4],
                &pool4,
            )
            .unwrap();
        ens_k4
            .predict_block_into(
                RowBlockView::from(rm64),
                false,
                &mut out_k4[..b * 4],
                &pool4,
            )
            .unwrap();
    }

    ens_k1
        .predict_csr_f32_seq_into(csr_full, false, &mut out_k1)
        .unwrap();
    ens_k1
        .predict_block_into(RowBlockView::from(csr_full), false, &mut out_k1, &pool4)
        .unwrap();
    ens_wide
        .predict_col_major_f32_seq_into(cm_wide_full, false, &mut out_k1)
        .unwrap();
    ens_wide
        .predict_block_into(RowBlockView::from(cm_wide_full), false, &mut out_k1, &pool4)
        .unwrap();

    let (allocs, reallocs) = counting_alloc::stop_and_read();
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations across deep hybrid & ColMajor predict paths, got {allocs}"
    );
    assert_eq!(
        reallocs, 0,
        "expected 0 heap reallocations across deep hybrid & ColMajor predict paths, got {reallocs}"
    );

    // Also verify `CountingAllocator == 0` across shared-topology vector-leaf prediction
    // (`K in {3, 4, 7}`, compact + deep `d12` trees, RowMajor / ColMajor / Csr, seq & 4T).
    for &k in &[3usize, 4, 7] {
        let logical_trees = build_mixed_deep_trees(&mut rng, COLS_NARROW);
        let n_logical = logical_trees.len();
        let mut flat_trees = Vec::with_capacity(n_logical * k);
        let mut leaf_vectors = Vec::new();
        let mut tree_offsets = Vec::with_capacity(n_logical);
        for tree in &logical_trees {
            tree_offsets.push(leaf_vectors.len());
            let n_leaves = tree.num_leaves() as usize;
            let mut per_leaf_vals = vec![0.0_f64; n_leaves * k];
            for l in 0..n_leaves {
                let mut sum = 0.0_f64;
                for c in 0..k {
                    let v = 0.1 + rng.next_f64();
                    per_leaf_vals[l * k + c] = v;
                    sum += v;
                }
                for c in 0..k {
                    per_leaf_vals[l * k + c] /= sum * (n_logical as f64);
                }
            }
            leaf_vectors.extend_from_slice(&per_leaf_vals);
            for _ in 0..k {
                flat_trees.push(tree.clone());
            }
        }
        let shared_ens = TreeEnsemble::try_new(
            COLS_NARROW,
            vec![0.0; k],
            PostTransform::Identity,
            flat_trees,
        )
        .unwrap();
        let mut out_shared = vec![0.0_f64; MAX_B * k];

        counting_alloc::reset_and_start();
        for &b in &[1usize, 8, 16, 32, 64, 128, 512, MAX_B] {
            let rm32 = RowMajorView::try_new(&x32[..b * COLS_NARROW], b, COLS_NARROW).unwrap();
            let rm64 = RowMajorView::try_new(&x64[..b * COLS_NARROW], b, COLS_NARROW).unwrap();
            let cm32 =
                ColMajorView::try_new_strided(&cm32_strided, b, COLS_NARROW, MAX_B + 11).unwrap();
            shared_ens
                .predict_shared_topology_block_seq_into(
                    n_logical,
                    &leaf_vectors,
                    &tree_offsets,
                    false,
                    RowBlockView::from(rm32),
                    &mut out_shared[..b * k],
                )
                .unwrap();
            shared_ens
                .predict_shared_topology_block_into(
                    n_logical,
                    &leaf_vectors,
                    &tree_offsets,
                    false,
                    RowBlockView::from(rm32),
                    &mut out_shared[..b * k],
                    &pool4,
                )
                .unwrap();
            shared_ens
                .predict_shared_topology_block_into(
                    n_logical,
                    &leaf_vectors,
                    &tree_offsets,
                    false,
                    RowBlockView::from(rm64),
                    &mut out_shared[..b * k],
                    &pool4,
                )
                .unwrap();
            shared_ens
                .predict_shared_topology_block_into(
                    n_logical,
                    &leaf_vectors,
                    &tree_offsets,
                    false,
                    RowBlockView::from(cm32),
                    &mut out_shared[..b * k],
                    &pool4,
                )
                .unwrap();
        }
        shared_ens
            .predict_shared_topology_block_into(
                n_logical,
                &leaf_vectors,
                &tree_offsets,
                false,
                RowBlockView::from(csr_full),
                &mut out_shared,
                &pool4,
            )
            .unwrap();
        let (s_allocs, s_reallocs) = counting_alloc::stop_and_read();
        assert_eq!(
            s_allocs, 0,
            "K={k}: expected 0 heap allocations in shared-topology predict, got {s_allocs}"
        );
        assert_eq!(
            s_reallocs, 0,
            "K={k}: expected 0 heap reallocations in shared-topology predict, got {s_reallocs}"
        );
    }
}

/// Builds a full dense `depth`-level numerical tree (`2^depth` leaves, `2^(depth+1) - 1` nodes)
/// to explicitly exercise large-tree (`nodes.len() * 32 > 24 KiB`) single-tree L1d streaming
/// alongside compact batched trees.
fn build_full_balanced_tree(
    rng: &mut Xoshiro256PlusPlus,
    n_features: usize,
    depth: usize,
    thresholds: &[f64],
) -> FlatTree {
    let n_internal = (1usize << depth) - 1;
    let n_leaves = 1usize << depth;
    let mut nodes = Vec::with_capacity(n_internal + n_leaves);
    for idx in 0..n_internal {
        let d = (usize::BITS - (idx + 1).leading_zeros() - 1) as u8;
        let feat = ((rng.next_u64() as usize) % n_features) as u32;
        let thr = thresholds[(rng.next_u64() as usize) % thresholds.len()];
        let dl = (rng.next_u64() & 1) == 0;
        let lt = (idx & 3) == 1;
        nodes.push(TreeNode::numerical_split_with_flags(
            feat,
            thr,
            (2 * idx + 1) as u32,
            (2 * idx + 2) as u32,
            dl,
            lt,
            false,
            d,
        ));
    }
    for l in 0..n_leaves {
        nodes.push(TreeNode::leaf(
            (rng.next_f64() - 0.5) * 0.25,
            l as u32,
            depth as u8,
        ));
    }
    FlatTree::try_new(n_features, &nodes, None, Vec::new()).unwrap()
}

/// Verifies `0`-ULP parity for `TreeEnsemble::predict_shared_topology_block_{seq_,}into` AND
/// large-tree (`> 24 KiB` active nodes) adaptive `batch_len == 1` streaming against both the
/// independent safe scalar oracle and `TreeEnsemble::predict_block_seq_into` across:
/// - `K in {3, 4, 7}` (specialized `K = 3, 4` and general `K = 7`),
/// - depths `0..=11` including full `d = 10` (`2,047` nodes = `65.5 KiB`) and all 3 Hybrid Top-6
///   frontier regimes (`64/64`, `48..63`, `1..47`),
/// - all layouts (`RowMajor`, packed & strided `ColMajor`, `Csr`; `f32` & `f64`),
/// - crossover batch sizes (`1, 7, 16, 32, 48, 64, 96, 128, 129, 512, 2051`),
/// - `-0.0` sign-bit preservation and categorical earliest-row error determinism.
#[test]
fn large_batch_shared_topology_and_large_tree_adaptive_batch_zero_ulp_oracle() {
    let _guard = shared_test_guard();
    let mut rng = Xoshiro256PlusPlus::from_seed(0xB101_54A7_E001_u64);
    let thresholds = [-2.0, -0.5, -0.0, 0.0, 0.5, 1.5, f64::INFINITY];
    const N_COLS: usize = 16;

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
    let pool14 = ThreadPool::new(if cfg!(miri) { 3 } else { 14 }).unwrap();

    // Build canonical topology trees mixing stumps, d=4, d=6, full balanced d=10 (> 64 KiB on
    // native to trigger adaptive batch_len == 1), and all 3 hybrid frontier regimes.
    let canonical_trees: Vec<FlatTree> = if cfg!(miri) {
        vec![
            FlatTree::try_stump(N_COLS, 0.0, None).unwrap(),
            build_numerical_tree(
                &mut rng,
                N_COLS,
                4,
                CmpMode::Le,
                DefaultDir::AllLeft,
                false,
                &thresholds,
                0.2,
            ),
            build_numerical_tree(
                &mut rng,
                N_COLS,
                6,
                CmpMode::Mixed,
                DefaultDir::Mixed,
                true,
                &thresholds,
                0.2,
            ),
            build_controlled_frontier_hybrid_tree(
                &mut rng,
                N_COLS,
                64,
                4,
                CmpMode::Le,
                DefaultDir::AllLeft,
                &thresholds,
                false,
            ),
            build_controlled_frontier_hybrid_tree(
                &mut rng,
                N_COLS,
                52,
                5,
                CmpMode::Lt,
                DefaultDir::Mixed,
                &thresholds,
                false,
            ),
            build_controlled_frontier_hybrid_tree(
                &mut rng,
                N_COLS,
                9,
                6,
                CmpMode::Mixed,
                DefaultDir::AllRight,
                &thresholds,
                false,
            ),
        ]
    } else {
        vec![
            FlatTree::try_stump(N_COLS, 0.0, None).unwrap(),
            build_numerical_tree(
                &mut rng,
                N_COLS,
                3,
                CmpMode::Le,
                DefaultDir::AllLeft,
                false,
                &thresholds,
                0.2,
            ),
            build_numerical_tree(
                &mut rng,
                N_COLS,
                6,
                CmpMode::Mixed,
                DefaultDir::Mixed,
                true,
                &thresholds,
                0.2,
            ),
            build_full_balanced_tree(&mut rng, N_COLS, 10, &thresholds),
            build_controlled_frontier_hybrid_tree(
                &mut rng,
                N_COLS,
                64,
                6,
                CmpMode::Le,
                DefaultDir::AllLeft,
                &thresholds,
                false,
            ),
            build_controlled_frontier_hybrid_tree(
                &mut rng,
                N_COLS,
                56,
                6,
                CmpMode::Lt,
                DefaultDir::Mixed,
                &thresholds,
                false,
            ),
            build_controlled_frontier_hybrid_tree(
                &mut rng,
                N_COLS,
                11,
                8,
                CmpMode::Mixed,
                DefaultDir::AllRight,
                &thresholds,
                false,
            ),
            build_full_balanced_tree(&mut rng, N_COLS, 10, &thresholds),
        ]
    };

    let batches: &[usize] = if cfg!(miri) {
        &[1, 16, 35]
    } else {
        &[1, 7, 16, 32, 48, 64, 96, 128, 129, 512, 2051]
    };
    let max_b = *batches.iter().max().unwrap();
    let mut x32_full = vec![0.0_f32; max_b * N_COLS];
    for v in &mut x32_full {
        let u = rng.next_u64();
        *v = if (u & 15) == 0 {
            f32::NAN
        } else if (u & 31) == 1 {
            -0.0_f32
        } else {
            ((rng.next_f64() - 0.5) * 5.0) as f32
        };
    }
    let x64_full: Vec<f64> = x32_full.iter().map(|&v| f64::from(v)).collect();

    // 1. Scalar K=1 adaptive large-tree (`batch_len == 1`) 0-ULP oracle check.
    {
        let ens_k1 = TreeEnsemble::try_new(
            N_COLS,
            vec![0.125],
            PostTransform::Identity,
            canonical_trees.clone(),
        )
        .unwrap();
        let b = max_b;
        let mut oracle = vec![0.0_f64; b];
        for r in 0..b {
            oracle[r] =
                oracle_eval_ensemble_row(&ens_k1, &x64_full[r * N_COLS..(r + 1) * N_COLS], false)
                    [0];
        }
        let rm32 = RowMajorView::try_new(&x32_full, b, N_COLS).unwrap();
        let rm64 = RowMajorView::try_new(&x64_full, b, N_COLS).unwrap();
        let mut o_seq = vec![0.0_f64; b];
        let mut o_1t = vec![0.0_f64; b];
        let mut o_14t = vec![0.0_f64; b];
        for (name, view) in [
            ("rm32", RowBlockView::from(rm32)),
            ("rm64", RowBlockView::from(rm64)),
        ] {
            ens_k1
                .predict_block_seq_into(view, false, &mut o_seq)
                .unwrap();
            ens_k1
                .predict_block_into(view, false, &mut o_1t, &pool1)
                .unwrap();
            ens_k1
                .predict_block_into(view, false, &mut o_14t, &pool14)
                .unwrap();
            assert_bits_eq(&o_seq, &oracle, &format!("large-tree K=1 {name} seq"));
            assert_bits_eq(&o_1t, &oracle, &format!("large-tree K=1 {name} 1T"));
            assert_bits_eq(&o_14t, &oracle, &format!("large-tree K=1 {name} 14T"));
        }
    }

    // 2. Shared-topology vector-leaf `K in {3, 4, 7}` 0-ULP oracle check.
    let ks: &[usize] = if cfg!(miri) { &[3, 4] } else { &[3, 4, 7] };
    let n_logical = canonical_trees.len();
    for &k in ks {
        let mut flat_trees = Vec::with_capacity(n_logical * k);
        let mut leaf_vectors = Vec::new();
        let mut tree_offsets = Vec::with_capacity(n_logical);

        for tree in &canonical_trees {
            tree_offsets.push(leaf_vectors.len());
            let n_leaves = tree.num_leaves() as usize;
            let mut per_leaf = vec![0.0_f64; n_leaves * k];
            for l in 0..n_leaves {
                let mut sum = 0.0_f64;
                for c in 0..k {
                    let v = 0.05 + rng.next_f64();
                    per_leaf[l * k + c] = v;
                    sum += v;
                }
                for c in 0..k {
                    per_leaf[l * k + c] /= sum * (n_logical as f64);
                }
            }
            leaf_vectors.extend_from_slice(&per_leaf);
            for c in 0..k {
                let mut nodes_c = tree.nodes().to_vec();
                for node in &mut nodes_c {
                    if node.is_leaf() {
                        let lid = node.leaf_id() as usize;
                        node.threshold_or_value = per_leaf[lid * k + c];
                    }
                }
                flat_trees.push(
                    FlatTree::try_new(N_COLS, &nodes_c, None, tree.cat_bitsets().to_vec()).unwrap(),
                );
            }
        }
        let ens = TreeEnsemble::try_new(N_COLS, vec![0.0; k], PostTransform::Identity, flat_trees)
            .unwrap();

        for &b in batches {
            let x32 = &x32_full[..b * N_COLS];
            let x64 = &x64_full[..b * N_COLS];
            let mut oracle = vec![0.0_f64; b * k];
            for r in 0..b {
                let expected =
                    oracle_eval_ensemble_row(&ens, &x64[r * N_COLS..(r + 1) * N_COLS], false);
                oracle[r * k..(r + 1) * k].copy_from_slice(&expected);
            }

            let rm32 = RowMajorView::try_new(x32, b, N_COLS).unwrap();
            let rm64 = RowMajorView::try_new(x64, b, N_COLS).unwrap();
            let cm32_buf = to_col_major(x32, b, N_COLS, b + 5, f32::INFINITY);
            let cm32 = ColMajorView::try_new_strided(&cm32_buf, b, N_COLS, b + 5).unwrap();
            let cm64_buf = to_col_major(x64, b, N_COLS, b + 5, f64::NEG_INFINITY);
            let cm64 = ColMajorView::try_new_strided(&cm64_buf, b, N_COLS, b + 5).unwrap();
            let (ind32, idx32, val32) = to_csr_f32(x32, b, N_COLS);
            let csr32 = CsrView::try_new(b, N_COLS, &ind32, &idx32, &val32).unwrap();

            // Verify bit-identity against standard `predict_block_seq_into` as well as oracle.
            let mut ref_ens = vec![0.0_f64; b * k];
            ens.predict_block_seq_into(RowBlockView::from(rm32), false, &mut ref_ens)
                .unwrap();
            assert_bits_eq(
                &ref_ens,
                &oracle,
                &format!("K={k} B={b} ensemble vs oracle"),
            );

            let mut out_seq = vec![0.0_f64; b * k];
            let mut out_1t = vec![0.0_f64; b * k];
            let mut out_4t = vec![0.0_f64; b * k];
            let mut out_14t = vec![0.0_f64; b * k];

            for (v_name, view) in [
                ("RowMajorF32", RowBlockView::from(rm32)),
                ("RowMajorF64", RowBlockView::from(rm64)),
                ("ColMajorF32-strided", RowBlockView::from(cm32)),
                ("ColMajorF64-strided", RowBlockView::from(cm64)),
                ("CsrF32", RowBlockView::from(csr32)),
            ] {
                ens.predict_shared_topology_block_seq_into(
                    n_logical,
                    &leaf_vectors,
                    &tree_offsets,
                    false,
                    view,
                    &mut out_seq,
                )
                .unwrap();
                ens.predict_shared_topology_block_into(
                    n_logical,
                    &leaf_vectors,
                    &tree_offsets,
                    false,
                    view,
                    &mut out_1t,
                    &pool1,
                )
                .unwrap();
                ens.predict_shared_topology_block_into(
                    n_logical,
                    &leaf_vectors,
                    &tree_offsets,
                    false,
                    view,
                    &mut out_4t,
                    &pool4,
                )
                .unwrap();
                ens.predict_shared_topology_block_into(
                    n_logical,
                    &leaf_vectors,
                    &tree_offsets,
                    false,
                    view,
                    &mut out_14t,
                    &pool14,
                )
                .unwrap();

                let tag = format!("shared K={k} B={b} {v_name}");
                assert_bits_eq(&out_seq, &oracle, &format!("{tag} seq"));
                assert_bits_eq(&out_1t, &oracle, &format!("{tag} 1T"));
                assert_bits_eq(&out_4t, &oracle, &format!("{tag} 4T"));
                assert_bits_eq(&out_14t, &oracle, &format!("{tag} 14T"));
            }
        }

        // Validation error contracts: wrong logical tree count or truncated table rejected cleanly.
        let rm_small = RowMajorView::try_new(&x32_full[..N_COLS], 1, N_COLS).unwrap();
        let mut small_out = vec![0.0_f64; k];
        assert!(matches!(
            ens.predict_shared_topology_block_seq_into(
                n_logical + 1,
                &leaf_vectors,
                &tree_offsets,
                false,
                RowBlockView::from(rm_small),
                &mut small_out,
            ),
            Err(ArborError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            ens.predict_shared_topology_block_seq_into(
                n_logical,
                &leaf_vectors[..leaf_vectors.len() - 1],
                &tree_offsets,
                false,
                RowBlockView::from(rm_small),
                &mut small_out,
            ),
            Err(ArborError::InvalidData { .. })
        ));
    }
}

#[test]
fn micro_batch_no_nan_and_mixed_default_zero_ulp_oracle() {
    let _guard = shared_test_guard();
    let mut rng = Xoshiro256PlusPlus::from_seed(0x0024_B326_4001);
    const N_COLS: usize = 32;
    let adversarial_thresholds = [
        -f64::from(f32::MAX) * 2.0,
        f64::from(f32::MIN),
        -1.5,
        -1e-50,
        -0.0,
        0.0,
        1e-50,
        f64::from(f32::from_bits(1)),
        0.25,
        1.5,
        f64::from(f32::MAX),
        f64::from(f32::MAX) * 2.0,
        f64::INFINITY,
    ];
    let mut trees = Vec::new();
    for (i, &depth) in [0usize, 1, 2, 3, 4, 5, 6, 6, 6, 7, 8].iter().enumerate() {
        let cmp = match i % 3 {
            0 => CmpMode::Le,
            1 => CmpMode::Lt,
            _ => CmpMode::Mixed,
        };
        trees.push(build_numerical_tree(
            &mut rng,
            N_COLS,
            depth,
            cmp,
            DefaultDir::Mixed,
            i % 2 == 0,
            &adversarial_thresholds,
            0.5,
        ));
    }
    let ens = TreeEnsemble::try_new(N_COLS, vec![0.125], PostTransform::Identity, trees).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();

    #[cfg(miri)]
    let batch_sizes: &[usize] = &[1, 8, 16, 32, 64];
    #[cfg(not(miri))]
    let batch_sizes: &[usize] = &[1, 8, 15, 16, 24, 31, 32, 48, 63, 64, 65, 96, 128];

    for has_nan in [false, true] {
        let mut x32 = vec![0.0_f32; 128 * N_COLS];
        for (idx, slot) in x32.iter_mut().enumerate() {
            let u = rng.next_f64();
            *slot = if has_nan && (idx % 37 == 0) {
                f32::NAN
            } else if idx % 19 == 0 {
                -0.0_f32
            } else if idx % 23 == 0 {
                f32::from_bits(1)
            } else if idx % 29 == 0 {
                -f32::from_bits(1)
            } else if idx % 31 == 0 {
                f32::MAX
            } else if idx % 41 == 0 {
                f32::MIN
            } else {
                ((u - 0.5) * 4.0) as f32
            };
        }
        let x64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();

        for &b in batch_sizes {
            let mut oracle = vec![0.0_f64; b];
            for r in 0..b {
                oracle[r] =
                    oracle_eval_ensemble_row(&ens, &x64[r * N_COLS..(r + 1) * N_COLS], false)[0];
            }
            let rv = RowMajorView::try_new(&x32[..b * N_COLS], b, N_COLS).unwrap();
            let mut out_seq = vec![0.0_f64; b];
            let mut out_par = vec![0.0_f64; b];
            ens.predict_block_seq_into(RowBlockView::from(rv), false, &mut out_seq)
                .unwrap();
            ens.predict_block_into(RowBlockView::from(rv), false, &mut out_par, &pool4)
                .unwrap();
            let tag = format!("micro B={b} has_nan={has_nan}");
            assert_bits_eq(&out_seq, &oracle, &format!("{tag} seq"));
            assert_bits_eq(&out_par, &oracle, &format!("{tag} 4T"));
        }
    }
}

#[test]
fn compact_deep_tree_and_level6_permute_zero_ulp_oracle() {
    let _guard = shared_test_guard();
    let mut rng = Xoshiro256PlusPlus::from_seed(0xC0FA_C712_0001);
    const N_COLS: usize = 32;
    let adversarial_thresholds = [
        -f64::from(f32::MAX) * 2.0,
        f64::from(f32::MIN),
        -1.5,
        -0.333_333_333_333_333_3,
        -1e-50,
        -0.0,
        0.0,
        1e-50,
        f64::from(f32::from_bits(1)),
        0.333_333_333_333_333_3,
        1.5,
        f64::from(f32::MAX),
        f64::from(f32::MAX) * 2.0,
        f64::INFINITY,
    ];

    // Build a mixed-depth ensemble covering:
    // - Complete d=6 (all 64 Level-6 slots across 32..40, 40..48, 48..56, 56..64)
    // - Dense, mostly-dense, and sparse d=7..=12 trees exercising both CompactNodeF32
    //   and TreeNode NO_NAN fallback paths across LE, LT, MIXED, and mixed default_left.
    let mut trees = Vec::new();
    for (i, &(depth, skewed)) in [
        (6usize, false),
        (6, true),
        (7, false),
        (8, false),
        (8, true),
        (10, true),
        (12, true),
    ]
    .iter()
    .enumerate()
    {
        let cmp = match i % 3 {
            0 => CmpMode::Le,
            1 => CmpMode::Lt,
            _ => CmpMode::Mixed,
        };
        let def = match i % 3 {
            0 => DefaultDir::AllLeft,
            1 => DefaultDir::AllRight,
            _ => DefaultDir::Mixed,
        };
        trees.push(build_numerical_tree(
            &mut rng,
            N_COLS,
            depth,
            cmp,
            def,
            skewed,
            &adversarial_thresholds,
            0.25,
        ));
    }
    let ens = TreeEnsemble::try_new(N_COLS, vec![-0.125], PostTransform::Identity, trees).unwrap();
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();

    #[cfg(miri)]
    let batch_sizes: &[usize] = &[16, 33];
    #[cfg(not(miri))]
    let batch_sizes: &[usize] = &[32, 64, 128, 1024, 2100];

    let max_b = *batch_sizes.last().unwrap();
    for has_nan in [false, true] {
        let mut x32 = vec![0.0_f32; max_b * N_COLS];
        for (idx, slot) in x32.iter_mut().enumerate() {
            let u = rng.next_f64();
            *slot = if has_nan && (idx % 43 == 0) {
                f32::NAN
            } else if idx % 17 == 0 {
                -0.0_f32
            } else if idx % 23 == 0 {
                f32::from_bits(1)
            } else if idx % 29 == 0 {
                -f32::from_bits(1)
            } else if idx % 31 == 0 {
                f32::MAX
            } else if idx % 37 == 0 {
                f32::MIN
            } else {
                ((u - 0.5) * 4.0) as f32
            };
        }
        let x64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();

        for &b in batch_sizes {
            let mut oracle = vec![0.0_f64; b];
            for r in 0..b {
                oracle[r] =
                    oracle_eval_ensemble_row(&ens, &x64[r * N_COLS..(r + 1) * N_COLS], false)[0];
            }
            let rv = RowMajorView::try_new(&x32[..b * N_COLS], b, N_COLS).unwrap();
            let mut out_seq = vec![0.0_f64; b];
            let mut out_1t = vec![0.0_f64; b];
            let mut out_4t = vec![0.0_f64; b];
            ens.predict_block_seq_into(RowBlockView::from(rv), false, &mut out_seq)
                .unwrap();
            ens.predict_block_into(RowBlockView::from(rv), false, &mut out_1t, &pool1)
                .unwrap();
            ens.predict_block_into(RowBlockView::from(rv), false, &mut out_4t, &pool4)
                .unwrap();
            let tag = format!("compact_deep_l6 B={b} has_nan={has_nan}");
            assert_bits_eq(&out_seq, &oracle, &format!("{tag} seq"));
            assert_bits_eq(&out_1t, &oracle, &format!("{tag} 1T"));
            assert_bits_eq(&out_4t, &oracle, &format!("{tag} 4T"));
        }
    }
}

/// Independent safe scalar oracle returning the terminal leaf ID of a [`FlatTree`].
fn oracle_eval_tree_leaf_id(tree: &FlatTree, row: &[f64]) -> u32 {
    let nodes = tree.nodes();
    let mut idx = 0usize;
    loop {
        let node = &nodes[idx];
        if node.is_leaf() {
            return node.leaf_id();
        }
        let val = row[node.feature as usize];
        let go_left = if val.is_nan() {
            node.default_left()
        } else if node.is_strict_lt() {
            val < node.threshold()
        } else {
            val <= node.threshold()
        };
        idx = if go_left {
            node.left_child as usize
        } else {
            node.right_child() as usize
        };
    }
}

/// Builds a validated numerical [`FlatTree`] with exact `target_depth` and exact `target_leaves`
/// (`nodes.len() == 2 * target_leaves - 1`), supporting all frontier density regimes up to
/// `d = 20` and `> 20,000` nodes.
#[allow(clippy::too_many_arguments)]
fn build_exact_sized_deep_tree(
    rng: &mut Xoshiro256PlusPlus,
    n_features: usize,
    target_depth: usize,
    target_leaves: usize,
    cmp: CmpMode,
    def: DefaultDir,
    thresholds: &[f64],
    leaf_scale: f64,
) -> FlatTree {
    struct Tmp {
        is_leaf: bool,
        feature: u32,
        threshold: f64,
        default_left: bool,
        strict_lt: bool,
        left: usize,
        right: usize,
        leaf_value: f64,
        depth: usize,
    }

    let mut nodes = vec![Tmp {
        is_leaf: true,
        feature: 0,
        threshold: 0.0,
        default_left: true,
        strict_lt: false,
        left: 0,
        right: 0,
        leaf_value: 0.0,
        depth: 0,
    }];
    let mut active_leaves = vec![0usize];
    let mut split_counter = 0usize;
    let mut reached_depth = false;

    while active_leaves.len() < target_leaves {
        // Drive one spine all the way to `target_depth` first, then expand breadth-first /
        // pseudo-randomly so both dense (depth-6 frontier == 64) and sparse trees are covered.
        let pick_pos = if !reached_depth {
            active_leaves
                .iter()
                .enumerate()
                .max_by_key(|&(_, &ni)| nodes[ni].depth)
                .map(|(p, _)| p)
                .unwrap()
        } else {
            let mut chosen = None;
            for _ in 0..8 {
                let p = (rng.next_u64() as usize) % active_leaves.len();
                if nodes[active_leaves[p]].depth < target_depth {
                    chosen = Some(p);
                    break;
                }
            }
            match chosen {
                Some(p) => p,
                None => match active_leaves
                    .iter()
                    .position(|&ni| nodes[ni].depth < target_depth)
                {
                    Some(p) => p,
                    None => break,
                },
            }
        };

        let ni = active_leaves.swap_remove(pick_pos);
        let d = nodes[ni].depth;
        if d + 1 == target_depth {
            reached_depth = true;
        }
        let left = nodes.len();
        let right = left + 1;
        let feat = ((rng.next_u64() as usize) % n_features) as u32;
        let threshold = thresholds[(rng.next_u64() as usize) % thresholds.len()];
        let default_left = match def {
            DefaultDir::AllLeft => true,
            DefaultDir::AllRight => false,
            DefaultDir::Mixed => (rng.next_u64() & 1) == 0,
        };
        let strict_lt = match cmp {
            CmpMode::Le => false,
            CmpMode::Lt => true,
            CmpMode::Mixed => (split_counter & 1) == 0,
        };
        split_counter += 1;

        nodes[ni].is_leaf = false;
        nodes[ni].feature = feat;
        nodes[ni].threshold = threshold;
        nodes[ni].default_left = default_left;
        nodes[ni].strict_lt = strict_lt;
        nodes[ni].left = left;
        nodes[ni].right = right;

        for _ in 0..2 {
            nodes.push(Tmp {
                is_leaf: true,
                feature: 0,
                threshold: 0.0,
                default_left: true,
                strict_lt: false,
                left: 0,
                right: 0,
                leaf_value: (rng.next_f64() - 0.5) * 2.0 * leaf_scale,
                depth: d + 1,
            });
        }
        active_leaves.push(left);
        active_leaves.push(right);
    }

    let mut leaf_id = 0u32;
    let flat: Vec<TreeNode> = nodes
        .iter()
        .map(|n| {
            let depth_u8 = n.depth.min(usize::from(u8::MAX)) as u8;
            if n.is_leaf {
                let id = leaf_id;
                leaf_id += 1;
                TreeNode::leaf(n.leaf_value, id, depth_u8)
            } else {
                TreeNode::numerical_split_with_flags(
                    n.feature,
                    n.threshold,
                    n.left as u32,
                    n.right as u32,
                    n.default_left,
                    n.strict_lt,
                    false,
                    depth_u8,
                )
            }
        })
        .collect();
    FlatTree::try_new(n_features, &flat, None, Vec::new()).unwrap()
}

/// Verifies `0`-ULP `single == seq == 1T == NT` parity across `d in {6, 12, 15, 16, 20}` and
/// exact node-count boundaries straddling `4095, 4096, 8179, 16384, 20000` for BOTH
/// `predict_block_*` (RM + CM) and `predict_leaf_matrix_*` (both mixed-depth and `d > 6`-only
/// Hybrid Top-6 + `CompactNodeF32` paths), plus zero-allocation verification.
#[test]
fn deep_compact_16k_and_hybrid_leaf_matrix_zero_ulp_and_zero_alloc_oracle() {
    let _guard = shared_test_guard();
    let mut rng = Xoshiro256PlusPlus::from_seed(0xD16C_0A9A_0007);
    const N_COLS: usize = 24;
    let thresholds = [
        -2.5,
        -1.0,
        -0.333_333_333_333_333_3,
        -1e-9,
        -0.0,
        0.0,
        f64::from(f32::from_bits(1)),
        0.333_333_333_333_333_3,
        1.0,
        2.5,
        f64::INFINITY,
    ];

    // Full binary trees have odd node count `2 * leaves - 1`:
    // Native covers exact boundaries 127 (d=6), 4095 (d=12), 4097 (d=12 > 4096),
    // 8179 (d=15/et-d16 scale), 16383 (d=16 <= 16384), and 20001 (d=20 > 16384 fallback).
    let specs: &[(usize, usize, CmpMode, DefaultDir)] = if cfg!(miri) {
        &[
            (6, 32, CmpMode::Le, DefaultDir::AllLeft),
            (12, 128, CmpMode::Lt, DefaultDir::AllRight),
            (15, 256, CmpMode::Mixed, DefaultDir::Mixed),
            (16, 257, CmpMode::Le, DefaultDir::Mixed),
            (20, 301, CmpMode::Mixed, DefaultDir::AllRight),
        ]
    } else {
        &[
            (6, 64, CmpMode::Le, DefaultDir::AllLeft),
            (12, 2048, CmpMode::Le, DefaultDir::AllLeft), // 4095 nodes
            (12, 2049, CmpMode::Lt, DefaultDir::AllRight), // 4097 nodes (> 4096)
            (15, 4090, CmpMode::Mixed, DefaultDir::Mixed), // 8179 nodes (et-d16 size)
            (16, 8192, CmpMode::Le, DefaultDir::Mixed),   // 16383 nodes (<= 16384 compact)
            (20, 10_001, CmpMode::Mixed, DefaultDir::AllRight), // 20001 nodes (> 16384 fallback)
        ]
    };

    let all_trees: Vec<FlatTree> = specs
        .iter()
        .map(|&(d, leaves, cmp, def)| {
            let t = build_exact_sized_deep_tree(
                &mut rng,
                N_COLS,
                d,
                leaves,
                cmp,
                def,
                &thresholds,
                0.5,
            );
            assert_eq!(t.max_depth() as usize, d);
            assert_eq!(t.nodes().len(), 2 * leaves - 1);
            t
        })
        .collect();
    let deep_only_trees: Vec<FlatTree> = all_trees
        .iter()
        .filter(|t| t.max_depth() > 6)
        .cloned()
        .collect();

    let ens_mixed =
        TreeEnsemble::try_new(N_COLS, vec![0.125], PostTransform::Identity, all_trees).unwrap();
    let ens_deep_only = TreeEnsemble::try_new(
        N_COLS,
        vec![-0.25],
        PostTransform::Identity,
        deep_only_trees,
    )
    .unwrap();

    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(if cfg!(miri) { 2 } else { 4 }).unwrap();
    // Synchronize newly spawned worker threads past runtime TLS startup before zero-alloc checks.
    pool4.broadcast(|_, _| {});

    // Include both fallback (< compact_deep_min_rows) and compact (>= 1024) batch sizes.
    let batch_sizes: &[usize] = if cfg!(miri) {
        &[17, 33]
    } else {
        &[65, 257, 1025]
    };
    let max_b = *batch_sizes.iter().max().unwrap();

    for &has_nan in &[false, true] {
        let mut x32 = vec![0.0_f32; max_b * N_COLS];
        for (idx, slot) in x32.iter_mut().enumerate() {
            let u = rng.next_f64();
            *slot = if has_nan && (idx % 37 == 0) {
                f32::NAN
            } else if idx % 19 == 0 {
                -0.0_f32
            } else if idx % 23 == 0 {
                f32::from_bits(1)
            } else {
                ((u - 0.5) * 6.0) as f32
            };
        }
        let x64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();

        for (label, ens) in [("mixed", &ens_mixed), ("deep_only", &ens_deep_only)] {
            let n_trees = ens.num_trees();
            let trees = ens.flat_trees().unwrap();
            let mut pred_oracle_full = vec![0.0_f64; max_b];
            let mut lm_oracle_full = vec![0u32; max_b * n_trees];
            for r in 0..max_b {
                let row64 = &x64[r * N_COLS..(r + 1) * N_COLS];
                pred_oracle_full[r] = oracle_eval_ensemble_row(ens, row64, true)[0];
                for (t_idx, tree) in trees.iter().enumerate() {
                    lm_oracle_full[r * n_trees + t_idx] = oracle_eval_tree_leaf_id(tree, row64);
                }
            }

            for &b in batch_sizes {
                let rm = &x32[..b * N_COLS];
                let rv = RowMajorView::try_new(rm, b, N_COLS).unwrap();
                let cm_buf = to_col_major(rm, b, N_COLS, b, 0.0_f32);
                let cv = ColMajorView::try_new(&cm_buf, b, N_COLS).unwrap();
                let pred_oracle = &pred_oracle_full[..b];
                let lm_oracle = &lm_oracle_full[..b * n_trees];

                for (layout, block) in [
                    ("rm", RowBlockView::from(rv)),
                    ("cm", RowBlockView::from(cv)),
                ] {
                    let mut p_seq = vec![f64::NAN; b];
                    let mut p_1t = vec![f64::NAN; b];
                    let mut p_nt = vec![f64::NAN; b];
                    ens.predict_block_seq_into(block, true, &mut p_seq).unwrap();
                    ens.predict_block_into(block, true, &mut p_1t, &pool1)
                        .unwrap();
                    ens.predict_block_into(block, true, &mut p_nt, &pool4)
                        .unwrap();
                    let tag = format!("{label} {layout} B={b} nan={has_nan}");
                    assert_bits_eq(&p_seq, pred_oracle, &format!("{tag} pred seq"));
                    assert_bits_eq(&p_1t, pred_oracle, &format!("{tag} pred 1T"));
                    assert_bits_eq(&p_nt, pred_oracle, &format!("{tag} pred NT"));

                    let mut l_seq = vec![u32::MAX; b * n_trees];
                    let mut l_1t = vec![u32::MAX; b * n_trees];
                    let mut l_nt = vec![u32::MAX; b * n_trees];
                    ens.predict_leaf_matrix_seq_into(block, &mut l_seq).unwrap();
                    ens.predict_leaf_matrix_into(block, &mut l_1t, &pool1)
                        .unwrap();
                    ens.predict_leaf_matrix_into(block, &mut l_nt, &pool4)
                        .unwrap();
                    assert_eq!(l_seq, lm_oracle, "{tag} leaf_matrix seq");
                    assert_eq!(l_1t, lm_oracle, "{tag} leaf_matrix 1T");
                    assert_eq!(l_nt, lm_oracle, "{tag} leaf_matrix NT");
                }
            }
        }
    }

    // Zero-allocation check on deep compact + Hybrid LeafMatrix paths (`1T` and `NT`).
    #[cfg(not(miri))]
    {
        drop(_guard);
        let _ex_guard = counting_alloc::exclusive_guard();
        let b = 1024usize;
        let mut x32 = vec![0.0_f32; b * N_COLS];
        for (i, slot) in x32.iter_mut().enumerate() {
            *slot = ((i % 97) as f32 - 48.0) * 0.05;
        }
        let rv = RowMajorView::try_new(&x32, b, N_COLS).unwrap();
        let block = RowBlockView::from(rv);
        let mut out_pred = vec![0.0_f64; b];
        let mut out_lm = vec![0u32; b * ens_deep_only.num_trees()];

        // Warm pools once before starting zero-alloc counter.
        ens_deep_only
            .predict_block_into(block, true, &mut out_pred, &pool4)
            .unwrap();
        ens_deep_only
            .predict_leaf_matrix_into(block, &mut out_lm, &pool4)
            .unwrap();

        counting_alloc::reset_and_start();
        ens_deep_only
            .predict_block_seq_into(block, true, &mut out_pred)
            .unwrap();
        ens_deep_only
            .predict_block_into(block, true, &mut out_pred, &pool1)
            .unwrap();
        ens_deep_only
            .predict_block_into(block, true, &mut out_pred, &pool4)
            .unwrap();
        ens_deep_only
            .predict_leaf_matrix_seq_into(block, &mut out_lm)
            .unwrap();
        ens_deep_only
            .predict_leaf_matrix_into(block, &mut out_lm, &pool1)
            .unwrap();
        ens_deep_only
            .predict_leaf_matrix_into(block, &mut out_lm, &pool4)
            .unwrap();
        let (allocs, reallocs) = counting_alloc::stop_and_read();
        assert_eq!(
            (allocs, reallocs),
            (0, 0),
            "deep compact predict + hybrid leaf_matrix must perform zero heap allocations"
        );
    }
}

/// WP-6B-2 differential oracle verifying `CompiledPredictPlan`, `FlatTree` Top-3 `64xP` L1d
/// transpose, `B = 1` 4-tree software-pipelined traversal, mutator invalidation, and 100-call
/// post-warmup `CountingAllocator == (0, 0)` across all layouts, depths, and batch tails.
#[test]
fn wp6b2_flat_top3_b1_pipelined_and_plan_lifecycle_zero_ulp_and_zero_alloc_oracle() {
    let _guard = shared_test_guard();
    let mut rng = Xoshiro256PlusPlus::from_seed(0x006B_2F1A_7001);
    let pool1 = ThreadPool::new(1).unwrap();
    let pool4 = ThreadPool::new(4).unwrap();
    // Synchronize newly spawned worker threads past runtime TLS startup before zero-alloc checks.
    pool4.broadcast(|_, _| {});

    let batch_sizes: &[usize] = if cfg!(miri) {
        &[1, 3, 8, 17, 33]
    } else {
        &[
            1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 517, 2051,
        ]
    };
    let col_counts: &[usize] = if cfg!(miri) {
        &[1, 7]
    } else {
        &[1, 7, 32, 64, 65]
    };
    let max_b = *batch_sizes.last().unwrap();

    for &n_cols in col_counts {
        let thresholds = [-1.5, -0.0, 0.0, 0.35, 1.5, f64::INFINITY];
        let mut x32 = vec![0.0_f32; max_b * n_cols];
        for (i, slot) in x32.iter_mut().enumerate() {
            *slot = match i % 22 {
                0..=3 => f32::NAN, // ~18% NaN
                4 => -0.0_f32,
                5 => 0.0_f32,
                6 => f32::from_bits(1),
                7 => -f32::from_bits(1),
                _ => ((rng.next_f64() - 0.5) * 4.0) as f32,
            };
        }
        if n_cols >= 7 {
            for r in 0..max_b {
                x32[r * n_cols + 2] = f32::NAN; // all-NaN column
                x32[r * n_cols + 5] = 0.25; // constant column
            }
        }
        let x64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();

        // Include stump + d=1..=6 + d=12 + d=18 with enough trees so Top-3 transpose engages for P<=64.
        let tree_counts: &[usize] = if cfg!(miri) {
            &[1, 4, 7]
        } else if n_cols == 32 {
            &[1, 3, 4, 5, 7, 16, 64]
        } else {
            &[4, 24]
        };

        for &n_trees in tree_counts {
            let depths_pool: &[usize] = &[0, 1, 2, 3, 4, 6, 12, 18];
            let trees: Vec<FlatTree> = (0..n_trees)
                .map(|t| {
                    let d = depths_pool[t % depths_pool.len()];
                    build_numerical_tree(
                        &mut rng,
                        n_cols,
                        d,
                        CmpMode::Mixed,
                        DefaultDir::Mixed,
                        true,
                        &thresholds,
                        0.15,
                    )
                })
                .collect();
            let ens =
                TreeEnsemble::try_new(n_cols, vec![0.125], PostTransform::Identity, trees).unwrap();

            let mut oracle_full = vec![0.0_f64; max_b];
            for r in 0..max_b {
                let row64 = &x64[r * n_cols..(r + 1) * n_cols];
                oracle_full[r] = oracle_eval_ensemble_row(&ens, row64, true)[0];
                let single = ens
                    .predict_row_raw_f32(&x32[r * n_cols..(r + 1) * n_cols])
                    .unwrap();
                assert_eq!(
                    single.to_bits(),
                    oracle_full[r].to_bits(),
                    "B=1 4-tree pipeline vs oracle mismatch P={n_cols} T={n_trees} r={r}"
                );
            }

            let sweep_b: &[usize] = if n_trees == 64 {
                batch_sizes
            } else if cfg!(miri) {
                &[1, 8, 33]
            } else {
                &[1, 7, 8, 16, 32, 64, 65, 517]
            };
            for &b in sweep_b {
                let rm32 = RowMajorView::try_new(&x32[..b * n_cols], b, n_cols).unwrap();
                let rm64 = RowMajorView::try_new(&x64[..b * n_cols], b, n_cols).unwrap();
                let stride = b + 5;
                let cm32_buf = to_col_major(&x32[..b * n_cols], b, n_cols, stride, f32::INFINITY);
                let cm64_buf =
                    to_col_major(&x64[..b * n_cols], b, n_cols, stride, f64::NEG_INFINITY);
                let cm32 = ColMajorView::try_new_strided(&cm32_buf, b, n_cols, stride).unwrap();
                let cm64 = ColMajorView::try_new_strided(&cm64_buf, b, n_cols, stride).unwrap();
                let (ind32, idx32, val32) = to_csr_f32(&x32[..b * n_cols], b, n_cols);
                let (ind64, idx64, val64) = to_csr_f64(&x64[..b * n_cols], b, n_cols);
                let csr32 = CsrView::try_new(b, n_cols, &ind32, &idx32, &val32).unwrap();
                let csr64 = CsrView::try_new(b, n_cols, &ind64, &idx64, &val64).unwrap();
                let expected = &oracle_full[..b];

                for (lname, view) in [
                    ("rm32", RowBlockView::from(rm32)),
                    ("rm64", RowBlockView::from(rm64)),
                    ("cm32", RowBlockView::from(cm32)),
                    ("cm64", RowBlockView::from(cm64)),
                    ("csr32", RowBlockView::from(csr32)),
                    ("csr64", RowBlockView::from(csr64)),
                ] {
                    let mut p_seq = vec![f64::NAN; b];
                    let mut p_1t = vec![f64::NAN; b];
                    let mut p_4t = vec![f64::NAN; b];
                    ens.predict_block_seq_into(view, true, &mut p_seq).unwrap();
                    ens.predict_block_into(view, true, &mut p_1t, &pool1)
                        .unwrap();
                    ens.predict_block_into(view, true, &mut p_4t, &pool4)
                        .unwrap();
                    let tag = format!("P={n_cols} T={n_trees} B={b} {lname}");
                    assert_bits_eq(&p_seq, expected, &format!("{tag} seq"));
                    assert_bits_eq(&p_1t, expected, &format!("{tag} 1T"));
                    assert_bits_eq(&p_4t, expected, &format!("{tag} 4T"));
                }
            }
        }
    }

    // Plan lifecycle: `PartialEq` cold == warm, `Clone`, and mutator invalidation parity.
    {
        let n_cols = 12usize;
        let thresholds = [-1.0, 0.0, 1.0];
        let mut ens_cold =
            TreeEnsemble::try_empty(n_cols, vec![0.05], PostTransform::Identity).unwrap();
        let trees: Vec<FlatTree> = (0..10)
            .map(|i| {
                build_numerical_tree(
                    &mut rng,
                    n_cols,
                    [3, 6, 12][i % 3],
                    CmpMode::Mixed,
                    DefaultDir::Mixed,
                    true,
                    &thresholds,
                    0.2,
                )
            })
            .collect();
        for t in &trees {
            ens_cold.push_tree(t.clone()).unwrap();
        }
        let mut ens_warm = ens_cold.clone();
        let x32: Vec<f32> = (0..64 * n_cols)
            .map(|i| ((i * 13) % 31) as f32 * 0.1 - 1.5)
            .collect();
        let x64: Vec<f64> = x32.iter().map(|&v| f64::from(v)).collect();
        let rv = RowMajorView::try_new(&x32, 64, n_cols).unwrap();
        let mut out = vec![0.0_f64; 64];
        ens_warm
            .predict_row_major_f32_seq_into(rv, true, &mut out)
            .unwrap();
        assert_eq!(ens_cold, ens_warm);

        let extra = build_numerical_tree(
            &mut rng,
            n_cols,
            6,
            CmpMode::Mixed,
            DefaultDir::Mixed,
            true,
            &thresholds,
            0.2,
        );
        ens_warm.push_tree(extra).unwrap();
        ens_warm.scale_tree(2, 0.75).unwrap();
        ens_warm.scale_all_trees(1.1).unwrap();
        ens_warm.truncate_trees(8).unwrap();
        ens_warm
            .predict_row_major_f32_seq_into(rv, true, &mut out)
            .unwrap();
        for r in 0..64 {
            let exp =
                oracle_eval_ensemble_row(&ens_warm, &x64[r * n_cols..(r + 1) * n_cols], true)[0];
            assert_eq!(
                out[r].to_bits(),
                exp.to_bits(),
                "mutator invalidation row {r}"
            );
        }
    }

    // 100 post-warmup calls zero-alloc gate across Flat d=6, Flat d=12, range, shared, leaf_matrix.
    #[cfg(not(miri))]
    {
        drop(_guard);
        let _ex = counting_alloc::exclusive_guard();
        const P: usize = 24;
        const MAX_B: usize = 520;
        let thresholds = [-1.5, -0.25, 0.0, 0.25, 1.5];
        let x32: Vec<f32> = (0..MAX_B * P)
            .map(|i| ((i * 29) % 41) as f32 * 0.1 - 2.0)
            .collect();

        let ens_d6 = TreeEnsemble::try_new(
            P,
            vec![0.1],
            PostTransform::Identity,
            (0..32)
                .map(|_| {
                    build_numerical_tree(
                        &mut rng,
                        P,
                        6,
                        CmpMode::Mixed,
                        DefaultDir::Mixed,
                        true,
                        &thresholds,
                        0.1,
                    )
                })
                .collect(),
        )
        .unwrap();
        let ens_d12 = TreeEnsemble::try_new(
            P,
            vec![0.1],
            PostTransform::Identity,
            (0..16)
                .map(|_| {
                    build_numerical_tree(
                        &mut rng,
                        P,
                        12,
                        CmpMode::Mixed,
                        DefaultDir::Mixed,
                        true,
                        &thresholds,
                        0.1,
                    )
                })
                .collect(),
        )
        .unwrap();
        const K_SHARED: usize = 4;
        let n_logical = 12usize;
        let mut shared_trees = Vec::with_capacity(n_logical * K_SHARED);
        let mut leaf_vectors = Vec::new();
        let mut offsets = Vec::with_capacity(n_logical);
        for _ in 0..n_logical {
            let base_t = build_numerical_tree(
                &mut rng,
                P,
                6,
                CmpMode::Mixed,
                DefaultDir::Mixed,
                true,
                &thresholds,
                0.1,
            );
            offsets.push(leaf_vectors.len());
            for _ in 0..(base_t.num_leaves() as usize * K_SHARED) {
                leaf_vectors.push((rng.next_f64() - 0.5) * 0.2);
            }
            for _ in 0..K_SHARED {
                shared_trees.push(base_t.clone());
            }
        }
        let ens_shared =
            TreeEnsemble::try_new(P, vec![0.0; K_SHARED], PostTransform::Softmax, shared_trees)
                .unwrap();

        let mut out1 = vec![0.0_f64; MAX_B];
        let mut out_k = vec![0.0_f64; MAX_B * K_SHARED];
        let mut leaves_d6 = vec![0u32; MAX_B * ens_d6.num_trees()];
        let mut leaves_d12 = vec![0u32; MAX_B * ens_d12.num_trees()];
        let full_view = RowBlockView::from(RowMajorView::try_new(&x32, MAX_B, P).unwrap());

        // Warmup outside zero-alloc gate.
        ens_d6
            .predict_block_into(full_view, true, &mut out1, &pool4)
            .unwrap();
        ens_d12
            .predict_block_into(full_view, true, &mut out1, &pool4)
            .unwrap();
        ens_shared
            .predict_shared_topology_block_into(
                n_logical,
                &leaf_vectors,
                &offsets,
                false,
                full_view,
                &mut out_k,
                &pool4,
            )
            .unwrap();
        ens_d12
            .predict_leaf_matrix_seq_into(full_view, &mut leaves_d12)
            .unwrap();

        counting_alloc::reset_and_start();
        for iter in 0..100usize {
            let b = [8usize, 16, 32, 64, 520][iter % 5];
            let rv = RowMajorView::try_new(&x32[..b * P], b, P).unwrap();
            let bv = RowBlockView::from(rv);
            ens_d6
                .predict_block_seq_into(bv, true, &mut out1[..b])
                .unwrap();
            ens_d12
                .predict_block_seq_into(bv, true, &mut out1[..b])
                .unwrap();
            ens_d6
                .predict_block_with_range_seq_into(bv, 4..20, true, &mut out1[..b])
                .unwrap();
            ens_shared
                .predict_shared_topology_block_seq_into(
                    n_logical,
                    &leaf_vectors,
                    &offsets,
                    false,
                    bv,
                    &mut out_k[..b * K_SHARED],
                )
                .unwrap();
            ens_d6
                .predict_leaf_matrix_seq_into(bv, &mut leaves_d6[..b * ens_d6.num_trees()])
                .unwrap();
            ens_d12
                .predict_leaf_matrix_seq_into(bv, &mut leaves_d12[..b * ens_d12.num_trees()])
                .unwrap();
        }
        let (allocs, reallocs) = counting_alloc::stop_and_read();
        assert_eq!(
            (allocs, reallocs),
            (0, 0),
            "expected (0, 0) allocs across 100 post-warmup WP-6B-2 Flat calls, got ({allocs}, {reallocs})"
        );
    }
}
