# Histogram SIMD Kernels & GBDT Objectives / Split Finding

Covers `arborsum_core::kernels::{histogram, math, objective, simd_x86, simd_avx512, vector_hist}` and `arborsum_gbdt::{objective, split, builder, oblivious, metrics}`.

---

## 1. Histogram Accumulation & Guarded Subtraction (`kernels::histogram`)

### 1.1 Cache-Line-Isolated `LeafHistLayout`
Every non-trivial feature $f$ receives a slot offset aligned to `FEATURE_BIN_STRIDE = 16` bins:
- `16 * sizeof(HistBin) = 256 B` (4 cache lines / 2 spatial-prefetcher sectors)
- `16 * sizeof(u32) = 64 B` (1 exact cache line)

Column-parallel workers never share a cache line across adjacent features.

### 1.2 4-Buffer Stack-Unrolled Dense & 3-Tier Sparse Builders
Dense random scatter-add `hist[bin] += gh` suffers severe store-to-load forwarding stalls whenever consecutive rows hit the same bin (e.g., low-cardinality or heavy-duplicate features). ArborSum eliminates this hazard via:
- **4-buffer stack unrolling:** Maintains 4 independent stack-allocated `(HistBin, u32)` accumulators for `DenseU4` (`<= 16` bins), `DenseU8` (`<= 256` bins), and `DenseU16` up to `DENSE_U16_MAX_4BUF_BINS = 384` (`4 * 384 * 20 B = 30.0 KiB < 32 KiB` L1d), processing 4 rows per loop iteration into independent buffers before a linear 4-way sum.
- **Zero-GPR AVX2 widening (`kernels/simd_x86.rs`):** On the default `GradHessPrecision::F32` path, widens packed `GradHess` (`f32, f32`) directly in vector registers via `vcvtps2pd` (`_mm_cvtps_pd`) and adds directly into `HistBin` (`__m128d`) without bouncing through GPRs. Opt-in `GradHessPrecision::F64` accumulates `GradHessF64` directly into `HistBin` via generic `<G: GradSample>` kernels without double-allocating `f32` buffers.
- **3-tier sparse histogram kernels:** Dynamically chooses between direct contiguous scan (root leaf), merge-join scan (dense leaf with high fill fraction), and binary-search / block-skip scan (small leaf on sparse column), followed by `reconstruct_most_freq_bin_from_hist` computing `mfb = leaf_total - sum_{b != mfb} bin[b]` under the `2^20` cancellation guard.

### 1.3 Squared-Guard AVX2 Histogram Subtraction
When splitting a parent leaf into `(small_child, large_child)`, ArborSum builds only `small_child` and computes `large_child = parent - small_child` provided `sub_depth < DEFAULT_MAX_HIST_SUB_DEPTH (8)`.

For every non-empty bin (`diff_count > 0`), subtraction checks three cancellation triggers:
1. Non-positive or non-finite Hessian (`diff_h <= 0.0 || !diff_h.is_finite() || !diff_g.is_finite()`).
2. Hessian cancellation: `max(|p_h|, |s_h|) > R * diff_h` where $R = 2^{20} = 1{,}048{,}576$ (retaining $\ge 32$ valid `f64` mantissa bits).
3. Gradient cancellation: `max(|p_g|, |s_g|) > R * max(|diff_g|, sqrt(diff_h))`.

In AVX2 (`simd_x86.rs`), trigger (3) avoids `vsqrtsd` on the hot path by testing the provably safe squared inequality `mg * mg <= CANCELLATION_R2_SAFE * diff_h` (where `CANCELLATION_R2_SAFE = R^2 * 0.999_999_999` and `mg <= 1e150`), achieving **`9.98x` speedup (`123.59 GB/s`)** over scalar with `0`-ULP parity. If ANY bin trips the guard, `subtract_histograms_in_place` returns `SubtractionStatus::NeedsRecompute` and `GbdtWorkspace` recomputes that leaf directly from rows.

### 1.4 LPT Dynamic Work-Stealing, L2-Tiled `ColWise`, `VectorLeaf`, & L1d-Tiled `kernels::math`
In column-wise mode, `GbdtWorkspace` profiles each `ExecutionGroup`'s scan cost once (`ExecGroupCostProfile`), sorts active groups in Longest Processing Time (LPT) descending order into 64-byte cache-line-aligned `HistWorkUnit` descriptors, and claims them dynamically across `ThreadPool` with `O(1)` skips for empty sparse leaves/blocks and constant leaves. Wide LLC-exceeding workloads use **L2 row-tiled multi-column `ColWise`** (`16,384`-row tiles reusing `(grad, idx)` across columns) paired with **`CpuTopology`-gated SMT 2-buffer fallback** when effective L1d per SMT thread drops below `FourBufAccum`'s working set, plus ping-pong `DoubleIndexBuf` eliminating copy-back barriers. Multi-output `VectorLeaf` (`FlatTree` and `ObliviousTree`, including cell-outer missing-value split scanning) delegates to isolated L0 AVX-512/AVX2 `kernels::vector_hist` with zero `_mm512_mask_storeu_pd` stalls. All transcendental GBDT objectives and metrics (`Poisson`, `Gamma`, `Tweedie`, `NormalNLL`, `Binary`, `MulticlassOva`, `MulticlassSoftmax`, `LambdaRank`, `XeNdcg`) execute over self-contained `256`-element L1d-tiled `kernels::math` (`exp_f64`, `ln_f64`, `ln_1p_f64`, `exp_clamped_scaled_f64_into`, `exp_shifted_f64_into`, `sigmoid_pair_f64_into`; `<= 1.0 ULP` vs 106-bit double-double oracle, `0`-ULP `Scalar == Avx2Fma == Avx512`).

---

## 2. All Sixteen GBDT Objectives, Boosting Modes & Leaf Renewal (`kernels::objective`, `gbdt::objective`)

| Objective | Sample Gradient $g_i$ | Sample Hessian $h_i$ | PostTransform / Notes |
| --- | --- | --- | --- |
| `L2` | $f_i - y_i$ | $1$ | `Identity`; shift-invariant deterministic weighted mean init |
| `L1` | $\operatorname{sign}(f_i - y_i)$ | $1$ | `Identity`; exact regularized weighted median leaf renewal |
| `Mape` | $\operatorname{sign}(f_i - y_i) / \max(1, |y_i|)$ | $1$ (`has_unit_hess`) | `Identity`; `max(1.0, |y|)` guard + zero-alloc weighted median renewal |
| `Huber { delta }` | $\text{clamp}(r_i, -\delta, \delta)$ | $\mathbf{1}[|r_i| \le \delta]$ | `Identity`; scale-relative Huber init-score Newton/bisection solver |
| `Quantile { alpha }` | $(1 - \alpha)\mathbf{1}[r_i > 0] - \alpha\mathbf{1}[r_i < 0]$ | $1$ | `Identity`; exact regularized weighted $\alpha$-quantile leaf renewal |
| `Poisson { max_delta_step }` | $e^{\hat{f}_i} - y_i$ | $\max(e^{\hat{f}_i}, 10^{-16})$ | `Exp`; $\hat{f}_i = \operatorname{clamp}(f_i, -50, 50)$ |
| `Gamma { max_delta_step }` | $1 - y_i e^{-\hat{f}_i}$ | $\max(y_i e^{-\hat{f}_i}, 10^{-16})$ | `Exp`; fail-closed `y <= 0.0` rejection, $\hat{f}_i \in [-50, 50]$ |
| `Tweedie { variance_power = p }` | $-y_i e^{(1-p)\hat{f}_i} + e^{(2-p)\hat{f}_i}$ | $\max((2-p)e^{(2-p)\hat{f}_i} - (1-p)y_i e^{(1-p)\hat{f}_i}, 10^{-16})$ | `Exp`; $p \in (1, 2)$, $\hat{f}_i \in [-50, 50]$ |
| `MultiRmse { K }` | $f_{i,k} - y_{i,k}$ | $1$ | `Identity`; `SeparateTrees` & `VectorLeaf` multi-output regression |
| `MultiQuantile { alphas }` | $(1 - \alpha_k)\mathbf{1}[r_{i,k} > 0] - \alpha_k\mathbf{1}[r_{i,k} < 0]$ | $1$ | `Identity`; per-channel regularized weighted quantile leaf renewal |
| `NormalNll` | $g_\mu = (\mu - y)e^{-2s}$, $g_s = 1 - z^2$ | $h_\mu = \max(e^{-2s}, 10^{-16})$, $h_s = \max(2 z^2, 2.0)$ | `Identity` ($K = 2$); global-monotone-descent Fisher–Observed majorizer (`NORMAL_NLL_LOG_SIGMA_HESS_FLOOR = 2.0`) |
| `BinaryLogLoss` | $\sigma(f_i) - y_i$ | $\max(\sigma(f_i)(1 - \sigma(f_i)), 10^{-16})$ | `Sigmoid`; branch-split overflow-free `sigmoid_pair_f64` |
| `MulticlassSoftmax { K }` | $p_{i,k} - \mathbf{1}[y_i = k]$ | $\max(2 p_{i,k}(1 - p_{i,k}), 10^{-16})$ | `Softmax`; max-shifted log-sum-exp |
| `MulticlassOva { K }` | $\sigma(f_{i,k}) - \mathbf{1}[y_i = k]$ | $\max(\sigma(f_{i,k})(1 - \sigma(f_{i,k})), 10^{-16})$ | `Sigmoid` ($K \ge 3$); fixed-block dual `(pos, neg)` wave init, `0`-ULP $K$-binary parity |
| `LambdaRank { k }` | $\sum_{y_i > y_j} \lambda_{ij} |\Delta \text{NDCG}_{ij}|$ | $\sum_{y_i > y_j} 2 \rho_{ij}(1 - \rho_{ij}) |\Delta \text{NDCG}_{ij}|$ | `Identity`; $G(y) = 2^y - 1$ ($y \le 30$), multi-query LPT & small-query SIMD batching |
| `XeNdcg { k }` | Argmax-split 3rd-order Neumann operator $(I + T + T^2) t^{(1)}$ | $\rho_i(1 - \rho_i)$ | `Identity`; tail-softmax underflow shift, stateless `1T == NT` `xendcg_query_rng` |

### Boosting Modes (`BoostingType::{Gbdt, Rf, Dart}`)
- **`Gbdt` (default):** Standard additive gradient boosting with shrinkage `learning_rate`.
- **`Rf` (Random Forest boosting mode):** Evaluates gradients/renewals against fixed `rf_init_scores`, compiles unit-shrinkage trees, tracks running-average `(init + tree_sum / m)` train and validation scores with zero drift, and atomically rescales retained trees by `1 / m_final` via `TreeEnsemble::scale_all_trees`.
- **`Dart(DartConfig)` (Dropouts meet Multiple Additive Regression Trees):** Deterministically selects dropped tree iterations per round (`skip_drop`, `uniform_drop`, Fisher-Yates `max_drop` cap, `s * K + c` multiclass coupling), reconstructs active margins from compact `QuantTree` history in $O(N \cdot \min(k, t - k))$, applies LightGBM or `xgboost_dart_mode` rescaling atomically via `TreeEnsemble::scale_tree`, and matches `Gbdt` to `0` ULP at the boundary (`drop_rate == 0.0` or `skip_drop == 1.0`).

### Regularized Weighted Quantile / Median Leaf Renewal
For L1, Mape, and Quantile, `reg_lambda` applies to the split-stage pseudo-Hessian. Renewal uses weighted residuals (with `1 / max(1, |y|)` weights for `Mape`), GOSS multipliers where applicable, and the L1 penalty `reg_alpha`. It passes zero quadratic penalty to `solve_regularized_weighted_quantile_in_place` because a fixed quadratic coefficient would make the solution depend on the units of the response.

Renewal visits parents before children. When smoothing or a monotone split requires a parent value, it computes the regularized residual median or quantile over the full node range using the same scratch buffer. For an increasing split this value bounds the left subtree from above and the right subtree from below. A decreasing split reverses those roles. Unconstrained splits propagate the inherited interval unchanged.

---

## 3. Exact Split Finding, Fisher Categoricals, GOSS & Constraints (`gbdt::split`)

### 3.1 Exact Objective Gain & Tie-Breaking
Let $T_\alpha(G) = \operatorname{sign}(G)\max(|G| - \alpha, 0)$. The unconstrained Newton step is $w^* = -T_\alpha(G) / (H + \lambda)$, optionally clamped by `max_delta_step` and `MonotoneBounds`, and blended by `path_smooth`:
$$w_{\text{smooth}} = \frac{n \cdot w_{\text{clamp}} + \text{path\_smooth} \cdot w_{\text{parent}}}{n + \text{path\_smooth}}.$$
When any clamp or smoothing shifts $w$ away from $w^*$, split gain evaluates the exact quadratic objective rather than $T_\alpha(G)^2 / (H + \lambda)$:
$$J(G, H, w) = -\bigl(2 G w + (H + \lambda) w^2 + 2 \alpha |w|\bigr), \qquad \text{gain} = J_L + J_R - J_P.$$
Candidates are accepted only if finite and strictly exceeding `min_split_gain.max(64 * f64::EPSILON * |J_P|)`, ranked by total order `(gain DESC, feature ASC, threshold_bin ASC, default_left DESC)`. For the unconstrained numerical common path (`reg_alpha == 0.0`, no `max_delta_step`, `path_smooth == 0.0`, no monotone constraints, and zero missing values), `evaluate_numerical_feature_split_with_bounds` delegates the full-feature scan to `arborsum_core::kernels::scan_unconstrained_numerical_split` — dispatching runtime AVX-512 `8x f64` (`simd_avx512.rs`), AVX2 `4x f64` (`simd_x86.rs`), or inline scalar for sparse prefixes / low-count leaves, with `0`-ULP `Scalar == Avx2 == Avx512` and `fast_unconstrained == general` bit identity (evaluating child leaf weights only once for the winning bin).

### 3.2 Exact Fisher Optimal Categorical Partitioning & Complement-Aware Bitsets
For categorical features:
1. If active cardinality $\le \text{max\_cat\_to\_onehot}$, evaluates exact one-vs-rest splits first.
2. Otherwise sorts active non-missing bins in $O(K \log K)$ ascending by smoothed Fisher ratio $G_k / (H_k + \text{cat\_smooth})$ and scans up to `max_cat_threshold` prefix cuts from both ends (`cat_l2` regularization, exact `u32` `min_data_per_group` eligibility).
3. To guarantee **`0`-ULP routing parity** between quantized training and raw-float `FlatTree` inference across rare-folded, inactive, unseen, negative, and `NaN` categories, `encode_raw_categorical_bitset` uses complement-aware initialization:
   - If `!default_left`: zero-initialize words and set bits for Left categories (unseen categories read `0` → Right).
   - If `default_left`: `!0`-initialize words and clear bits for Right categories (unseen categories read `1` → Left).

### 3.3 Monotone Constraints, Interaction Constraints & GOSS
- **Monotone constraints ($c_f \in \{-1, 0, +1\}$):** Splits enforce $w_L \le w_R$ (for $+1$) or $w_L \ge w_R$ (for $-1$) and propagate midpoint child bounds `[min_bound, mid]` and `[mid, max_bound]` down the tree (`propagate_monotone_bounds`), holding across both Newton and quantile-renewed leaves.
- **Interaction constraints (`InteractionTracker`):** Pre-allocates packed `u64` bitmasks per node; on split feature $f$, intersects the node's allowed mask with the union of groups containing the entire root-to-node feature path so every root-to-leaf path lies inside a single permitted group in $O(1)$ per feature check.
- **Tie-immune $O(N)$ GOSS:** Retains top $a \cdot N$ rows by $|g_i|$ deterministically (tie-broken by row index), uniformly samples $b \cdot N$ rows from the remaining $(1 - a)N$ pool via Knuth Algorithm S, and scales their `(grad, hess)` by $(1 - a) / b$.
