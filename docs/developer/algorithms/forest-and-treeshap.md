# Forest Ensembles, Isolation Forest & Exact TreeSHAP

Covers `arborsum-forest` and `arborsum-shap` (both `#![forbid(unsafe_code)]`). Multiclass histogram forests delegate scatter and Gini/Entropy prefix scans to isolated L0 SIMD `arborsum_core::kernels::forest_hist`; TreeSHAP delegates fixed-width `f64` quadrature, polynomial updates, and runtime-gated `avx512vpopcntdq` / AVX2 `pshufb` interventional popcount to isolated L0 SIMD `arborsum_core::kernels::shap_simd`, preserving `#![forbid(unsafe_code)]` across both L1 crates.

---

## 1. CART, Random Forest & ExtraTrees (`arborsum-forest`)

### 1.1 Cancellation-Free Impurity Mathematics (`impurity.rs`)
- **Centered MSE Regression:** Before packing sample targets into `GradHess` (`f32`) or `GradHessF64` (`f64`), ArborSum centers targets by the exact `f64` global weighted mean $\bar{y}_0$ (shift-invariant at $+10^{13}$ offsets). Split gain uses the algebraically factored non-negative identity:
  $$\Delta I_{\text{MSE}} = \frac{W_L W_R}{W_{\text{root}} W_P}(\mu_L - \mu_R)^2 \ge 0,$$
  eliminating catastrophic cancellation even when $y_i \approx 10^{13}$. Leaf and node statistics finalize directly in `f64` from raw `targets_f64` / `sample_weight_f64` before scaling by $1 / T$, and per-node impurities (`node_impurities()`) are computed bottom-up via subtraction-free Huygens aggregation.
- **Factored Gini, Base-2 Entropy & Natural-Log `EntropyLn` ($K \le 4096$):**
  - Binary & multiclass Gini evaluate factored squared probability-difference forms guaranteed $\ge 0$.
  - Base-2 Shannon entropy (`Entropy`) accumulates $-W_{U,c}\log_2(W_{U,c} / W_U)$ terms; natural-log entropy (`EntropyLn`) scales by $\ln 2$ (`-W_{U,c}\ln(W_{U,c} / W_U)`). Single-class binary folds ($K = 2$) and opt-in `soft_binary_targets` in $[0, 1]$ are supported natively.
- **Categorical Partitioning:**
  - Regression & binary classification use exact $O(m \log m)$ Fisher/Breiman ordering by target mean / positive-class proportion.
  - Multiclass uses exact $2^{m-1} - 1$ subset enumeration for active cardinality $m \le 8$, and class-permutation-equivariant $O(K m \log m)$ one-vs-rest + per-class probability sweeps for $m > 8$.
  - Complement-aware raw bitset encoding (`encode_raw_categorical_bitset`) guarantees `0`-ULP quantized-vs-raw routing parity.

### 1.2 Monotone Bootstrapping, Adaptive Builder & `0`-ULP OOB (`builder.rs`)
- **Per-tree forked PRNG streams:** Tree $t$ derives `master_rng.fork_stream(t as u64)`, making bootstrap draws, `mtry` draws, and ExtraTrees random thresholds invariant to thread count and dynamic work-stealing order.
- **Monotone `DoubleIndexBuf` multinomial bootstrap:** Draws multiplicities $m_i \sim \text{Multinomial}(N_{\text{boot}}, 1/N)$ and expands them in one $O(N)$ counting-sort pass into monotone non-decreasing `indices.active[0..N_boot]`, preserving sorted-index invariants required by `DataPartition` and sparse/EFB kernels while leaving `base_gh` immutable.
- **Dual-path adaptive builder:**
  - When `mtry >= n_non_trivial_features` (e.g., CART or `MaxFeatures::All`), runs smaller-first DFS with guarded `HistogramPool` / `ClassHistPool` subtraction (bounded to $\le 34$ slots even on depth-64 caterpillar trees; multiclass switches to L1d-compact 1-slot mode above `32 MiB/worker`).
  - When `mtry < n_non_trivial_features`, uses a 1-slot L1d-resident lazy Fisher-Yates feature scanner that skips node-constant features without wasting `mtry` draws.
- **ExtraTrees randomized splits:** For each sampled feature, draws `n_random_splits` uniform thresholds over the node's observed active bin range (numerical) or uniform proper non-empty subsets (categorical).
- **Row-parallel `0`-ULP OOB scoring:** Retains compact `QuantTree`s during fit and scores each row's out-of-bag trees in strict ascending tree order `t = 0..T` across disjoint row chunks — requiring zero raw floats, zero in-bag leakage (masking $\text{supp}(I_1) \cup \text{supp}(I_2)$ under honesty), supporting both `bootstrap == true` and subsampled `!bootstrap`, returning `NaN` on rows with zero OOB trees, and guaranteeing `0`-ULP `1T == NT` OOB predictions, $R^2$ / accuracy, and normalized MDI ($\sum_j \text{MDI}_j = 1.0$).

### 1.3 Honesty, Leaf Membership, Exact Splitting & Custom Split Rules (`membership.rs`, `exact.rs`)
- **Disjoint Honest Subsampling & Empty-Leaf Pruning (`HonestConfig`):** Splits each tree's draw into disjoint structure ($I_1$) and estimation ($I_2$) subsets ($I_1 \cap I_2 = \emptyset$) via two-stage Algorithm S (when `!bootstrap`) or Disjoint-Pool Multinomial (when `bootstrap`). Splits are selected strictly on $I_1$, leaves are populated strictly from $I_2$, and empty or zero-weight $I_2$ leaves are collapsed in reverse post-order while preserving BFS topology, dense `0..L` leaf IDs, and expectation conservation.
- **Compact CSR `ForestLeafMembership`, `SparseKernelWeights` & `KernelWeightsWorkspace`:** Stores per-tree leaf-to-training-row memberships in a two-level CSR structure. Querying a test point $x$ computes the exact sparse averaging weights $\alpha_i(x) = \frac{1}{T}\sum_{t=1}^{T} \frac{w_i \mathbf{1}[i \in L_t(x)]}{\sum_{j \in L_t(x)} w_j}$ ($\sum_i \alpha_i(x) = 1.0$) using a zero-allocation sparse accumulator (SPA) and reusable `KernelWeightsWorkspace` (`kernel_weights_block{_seq}_with_workspace_into`) plus zero-alloc CSR `weighted_quantiles_into[_with_workspace]` with `0`-ULP `1T == NT == seq` parity.
- **Structured Sampling & Custom Histogram Forests (`sampling.rs`, `histogram_custom.rs`):** `SamplingStrategy` (`Uniform`, `Clustered`, `Stratified`) with optional paired half-sample `paired_group_size` exposes `TreeGroupProvenance`; `HistogramCustomForestBuilder` statically dispatches user `HistogramSplitRule<Ctx>` + `NodeRelabeler<Ctx>` (`IdentityRelabeler`, `IS_NODE_INVARIANT`) over quantized datasets with zero hot-loop allocations.
- **Exact Numerical Splitting (`SplitStrategy::Exact`) & Custom Rules (`ExactSplitRule`):** Stores `f32` inputs natively in 4-byte columns (preserving full `f64` storage for `f64` inputs), sorts per-node slices with packed 8-byte `(f32, u32)` LSD radix sort keys (switching from `sort_unstable` at 256 rows and to 3-pass 11-11-10 radix sort at 2,048 rows), and pairs selective upfront presorting ($\le 128\text{ MiB}$) with L1d per-node sorting, exact tie grouping, reverse suffix sums (immune to large-offset cancellation), overflow-safe `safe_upper_bound_midpoint` thresholds, and both-direction `NaN` scans. `ExactCustomForestBuilder` statically dispatches user-implemented `ExactSplitRule`s with zero heap allocations inside `ExactCustomForestWorkspace::build_trees_zero_alloc`, validating caller-supplied `TreeSampleSplit::{InBag, Honest}` disjointness via an $O(|I_1| + |I_2|)$ stamp array upfront.

---

## 2. Continuous Raw-Float Isolation Forest (`isolation.rs`)

- **Raw-float subsampling:** Gathers $\psi$ subsample rows directly from `RowBlockView` into an L1/L2-resident column-major `f64` scratch buffer (`[col * psi + local_row]`), preserving exact outlier gaps without discrete 255-bin clipping.
- **Overflow-safe uniform cut:** `safe_uniform_split(min, max, u)` guarantees finite `min <= p < max` across extreme scales and `±f64::MAX`.
- **Exact $O(1)$ average BST path length $c(n)$:**
  $$c(n) = \begin{cases} 0 & n \le 1, \\ 1 & n = 2, \\ 2 H(n - 1) - \frac{2(n - 1)}{n} & n > 2, \end{cases}$$
  where $H(k)$ uses a compile-time Kahan-summed 65-entry `HARMONIC_LUT` for $k \le 64$ (eliminating the `27.6%` small-$n$ error at $n = 3$, yielding exact $c(3) = 5/3$) and a 5-term Euler-Maclaurin expansion for $k > 64$ (`< 1.31e-17` remainder, `< 0.5` ULP for all $k \le u32::\text{MAX}$).
- **Native `TreeEnsemble` encoding:** Each leaf stores $v_{t,\ell} = (d_\ell + c(n_\ell)) / T$ inside a standard `FlatTree`, so `TreeEnsemble::predict_block_into` computes $E[h(x)]$ directly via `FlatArrayTree<6>` / 8-row ILP, anomaly score is $s(x, \psi) = 2^{-E[h(x)] / c(\psi)}$, and `arborsum-shap` explains Isolation Forests natively.

---

## 3. Exact TreeSHAP Algorithms (`arborsum-shap`)

All three algorithms compile each `FlatTree` once into a `CompiledShapTree` with conserved bottom-up covers $r_{\text{left}}(u) + r_{\text{right}}(u) = 1$, deduplicated local feature indices (`0..U_t`), and full support for numerical, categorical, and LightGBM/XGBoost extended routing flags.

### 3.1 Algorithm 1: Division-Free Path-Dependent TreeSHAP (`path_dependent.rs`)
- **Complexity:** $O(T L D^2)$ time, $O(D^2)$ per-thread scratch.
- **Unscaled polynomial recurrence:** Instead of dividing by `zero_fraction` $z_k$ during `UNWIND` (which produces `NaN` when $z_k = 0$), ArborSum maintains unscaled polynomial coefficients $P_d(t) = \prod_{k=1}^{m_d} (z_k + o_k t)$ in immutable per-depth stack frames (`0..=D`).
- **Repeated features along a path:** When an edge splits on a feature $j$ already active at index $k$ in the parent frame, `extend_child` computes $z_{\text{new}} = z_{\text{old}} \cdot z_e$ and $o_{\text{new}} = o_{\text{old}} \land o_e$, unwinding the old factor without dividing by $z_k$ (exact polynomial synthetic division by $(t + z_k)$ when $o_{\text{old}}$ is true, or simple scaling by $z_e$ when $o_{\text{old}}$ is false) and pruning any zero-weight branch (`!o_new && z_new == 0.0`).
- At each leaf $\ell$ with value $v_\ell$ and $m$ active distinct features, exact Shapley Beta weights $B(i, m) = \frac{i!(m - i - 1)!}{m!}$ from `BetaWeightTable` extract each feature's attribution cleanly with zero divisions by $z_k$.

### 3.2 Algorithm 2: Gauss-Legendre Quadrature Linear TreeSHAP (`linear.rs`)
- **Complexity:** $O(T L \lceil D / 2 \rceil)$ time, $O(D \cdot N_q + U_t)$ per-thread scratch.
- **Eliminating Vandermonde blowup:** Classical Linear TreeSHAP reconstructs polynomial coefficients via Vandermonde interpolation whose condition number grows exponentially ($\kappa(V_D) \sim 2^{2D}$), degrading accuracy on deep trees ($D \ge 16$). ArborSum instead evaluates the Shapley integral directly:
  $$\int_0^1 P(u)\,du = \sum_{q=0}^{N_q - 1} w_q P(u_q),$$
  using an $N_q = \lceil D / 2 \rceil$-point **Gauss-Legendre quadrature rule on $[0, 1]$** (exact for all polynomials of degree $\le 2 N_q - 1 \ge D - 1$). Because all Gauss-Legendre weights are strictly positive ($\sum w_q = 1$), the numerical condition number is $\kappa = \sum |w_q| / \sum w_q = \mathbf{1.0}$ across all depths $D \ge 1$.
- **Precision & storage:** Compile-time 53-bit exact mirrored tables (`GL_1`, `GL_2`, `GL_4`, `GL_8`, `GL_16`, `GL_32`) store both $u_q$ and $1 - u_q$ explicitly (preventing $1 - u_q$ cancellation near $1$) for all $D \le 64$; trees with $D > 64$ compute a dynamic rule (`compute_dynamic_gl_rule`) once at explainer construction.
- **Division-free precomputed edge quadrature tables & dynamic row tiling:** `CompiledShapTree` precomputes division-free hot/cold per-edge quadrature tables (`LinearEdgeTables`) once at explainer construction so traversal avoids per-node divisions, `TreeShapAlgorithm::Auto` dispatches `PathDependent` only for trivial `max_depth <= 1` ensembles (`AUTO_PATH_DEPENDENT_MAX_DEPTH = 1`) and `Linear` for `max_depth >= 2`, and parallel batch evaluation uses dynamic row tiling (`DYNAMIC_ROW_TILE_MAX = 16`) for balanced load distribution.
- **Analytical hot-to-cold divergence cancellation:** When a repeated feature transitions from hot ($o_{\text{prev}} = 1$) to cold ($o_{\text{new}} = 0$) along an edge, dividing by the vanishing factor is eliminated analytically via $\delta_e[q] = -1 / ((1 - u_q) \cdot g_{\text{prev}}[q])$, guaranteeing exact `< 1e-12` parity with $O(T L D^2)$ `PathDependent` and the $2^p$ coalition oracle.
- **Pairwise SHAP interactions (`explain_interactions_block*_with_workspace_into`, `explain_interactions_row_f32_into`):** Conditions on each active feature $i$ along the tree and runs the exact Linear TreeSHAP pass in $O(T U_f L \lceil D / 2 \rceil)$ using reusable interaction workspaces (`allocate_interaction_workspace`) and odd-stride cache-line tile staging (`tile_out_buf`), enforcing `0.00e0` exact symmetry $\Phi_{i,j} = \Phi_{j,i}$, row-sum recovery $\sum_j \Phi_{i,j} = \phi_i$, and Efficiency $\phi_0 + \sum_{i,j} \Phi_{i,j} = f_{\text{raw}}(x)$.

### 3.3 Algorithm 3: Bitmask-Batched Interventional TreeSHAP (`interventional.rs`) & Background Cover
- **Interventional game:** Evaluates $v_x^{\text{int}}(S) = \frac{1}{M} \sum_{m=0}^{M-1} f_{\text{raw}}(x_S, z^{(m)}_{\sim S})$ across 64-background-row `u64` bitmask batches (supporting both `FlatTree` and `ObliviousTree`, scalar & vector-leaf) using runtime-gated `avx512vpopcntdq` / AVX2 `pshufb` leaf popcount in `kernels::shap_simd`, barrier-fused `validate_block_no_inf`, and precomputed `BetaWeightTable` weights — requiring zero `TreeNodeStat` metadata on `TreeEnsemble`.
- **Empirical background cover (`TreeShapExplainer::from_background_cover`):** Routes background dataset $Z$ in parallel (8-row branchless calibration) through `ensemble` to accumulate exact bottom-up leaf/internal covers, unlocking $O(T L \lceil D / 2 \rceil)$ Linear TreeSHAP and pairwise interactions on `stats == None` models such as imported XGBoost `.json` ensembles.
