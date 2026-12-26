# Adversarial Numerical Boundaries

Tree implementations often fail silently on degenerate floating-point values, deep subtraction chains, extreme weights, rare categories, zero-variance heteroscedastic targets, malformed model payloads, or ill-conditioned attribution polynomials. This document catalogues the exact adversarial boundary conditions audited and enforced across ArborSum (`v0.3.0` pre-release, `master` `a5b4c10`).

---

## 1. IEEE-754 Binning & Quantization (`arborsum-core::binning`)

| Boundary Condition | Failure Mode in Naive Engines | ArborSum Guarantee & Mechanism |
| --- | --- | --- |
| **Negative zero (`-0.0`) vs `+0.0`** | Split boundaries emit `-0.0` or bin `-0.0` inconsistently across passes. | `canonicalize_f64` maps `-0.0 -> +0.0` while preserving every finite subnormal (`±5e-324 .. ±2.225e-308`) and `NaN` bit-for-bit. |
| **Extreme `f64::MAX` / 1-ULP subnormal midpoints** | Naive `(a + b) / 2.0` overflows to `+inf` near `1e308` or collapses adjacent 1-ULP pairs so `u == b`. | `safe_upper_bound_midpoint(a, b)` splits same-sign (`a + 0.5*(b - a)`) vs opposite-sign (`0.5*a + 0.5*b`) and clamps to `b.next_down()`, mathematically guaranteeing finite `a <= u < b` for all finite IEEE-754 `a < b`. |
| **`±inf` in training or inference features** | Silently clamped into extreme bins or produces `NaN` thresholds. | Upfront deterministic validation rejects `±inf` with `ArborError::InvalidFloat` at the earliest lexicographic `(row, col)` regardless of thread count. |
| **Unseen `NaN` at inference time** | Model trained on data with zero missing values silently maps inference `NaN` to bin `0` or `0.0`. | `BinMapper::lookup` returns `BinLookup::UnseenMissing`, and both `FlatTree` and `ObliviousTree` unconditionally route `NaN` via `default_left` (set to majority-count child when training `miss_cnt == 0`). |
| **`{all finite} vs {NaN}` isolation split** | Split cannot isolate `NaN` when every finite value belongs on the same side. | Numerical split finder evaluates explicit `threshold_bin = k_fin - 1` (`threshold = f64::INFINITY`, `default_left = false`). Exported cleanly to native `.arbor`, native JSON (`"threshold_pos_inf": true`), LightGBM, and XGBoost (via child-swap `-f32::MAX`). |
| **Zero vs missing conflation** | Sparse storage drops zeros and confuses `0.0` with `NaN`. | Dedicated `missing_bin = Some(num_bins - 1)` is strictly disjoint from `0.0`; sparse storage omits `most_freq_bin`, never `NaN` unless `NaN` is explicitly the most frequent bin. |

---

## 2. Histogram Accumulation, Subtraction & EFB (`arborsum-core::kernels`, `dataset::efb`)

| Boundary Condition | Failure Mode in Naive Engines | ArborSum Guarantee & Mechanism |
| --- | --- | --- |
| **Catastrophic cancellation on deep trees / extreme weights (`2^20` guard)** | `parent - smaller_child` leaves negative Hessians or loses >20 mantissa bits on tiny leaves after subtracting `10^8`-weighted siblings (across both scalar and multi-output vector leaves). | Accumulates in `f64` (`HistBin`) with exact `u32` counts; enforces both `sub_depth < 32` and a 3-trigger squared cancellation guard (`CANCELLATION_RATIO_LIMIT = 2^20`, retaining `>= 32` valid `f64` mantissa bits) across scalar `FlatTree`, `VectorFlatState`, and `ObliviousTree` (via lock-free `sub_cancelled_parents` tracking). Any triggered bin returns `SubtractionStatus::NeedsRecompute`, forcing exact row-scan recomputation. |
| **`u32` overflow in bin counts** | Silent wrap-around on malformed inputs. | Checked count accumulation returns `ArborError::InvalidData` rather than wrapping. |
| **EFB `u16` capacity / conflict non-determinism** | Unseeded graph-coloring shuffle breaks `1T == NT`; `u16` bin offset wraps at `65_535`; dense bundle inflates memory on sparse inputs. | Deterministic `(sketch_degree DESC, nnz DESC, feature_id ASC)` ordering; exact `1 + sum(num_bins - 1) <= 65_535` checked in `usize`; lowest-feature-ID conflict winner; dense-bundle profitability guard (`dense_bytes <= 0.80 * unbundled_bytes`). |
| **Thread-count-dependent FP addition drift** | Parallel reduction order changes with thread count. | Under `deterministic = true`, thread-count-independent single-pass 4-buffer AVX2 `ColWise` accumulation (for `ForceColWise` and wide `Auto`), fixed `deterministic_row_block_size` (multiple of 32, default `2048`) sequential block accumulation (for `ForceRowWise` and narrow high-row `Auto`), and ascending stripe merges in `Oblivious` vector-leaf training guarantee `0`-ULP `1T == NT` within every mode and `0`-ULP `Unbundled == Lossless EFB`. |

---

## 3. GBDT Objectives, Constraints & Custom Substrate (`arborsum-gbdt`)

| Boundary Condition | Failure Mode in Naive Engines | ArborSum Guarantee & Mechanism |
| --- | --- | --- |
| **Hessian-interpolated sample counts (`min_child_samples`)** | Estimating `count ≈ round(sum_hess)` fails under sample weights, `BinaryLogLoss`, `Poisson`, `Gamma`, or `LambdaRank`. | Exact integer `u32` sample counts are accumulated alongside every `HistBin` and checked for both `min_child_samples` and categorical `min_data_per_group`. |
| **`Gamma` non-positive targets (`y <= 0`) & score overflow (`v0.3`)** | Clamping `y <= 0` silently to `eps` biases deviance and hides invalid inputs; `exp(-f)` overflows for extreme margins. | Strictly fail-closed: `y <= 0.0`, `NaN`, or `±inf` are rejected with `ArborError::InvalidData` / `InvalidFloat`. Raw log-link margins are clamped to `[-GAMMA_SCORE_CLAMP, GAMMA_SCORE_CLAMP]` (`±50.0`) with `GLM_HESS_FLOOR = 1e-16`. |
| **`NormalNLL` zero-variance & extreme target scales `1e-50 .. 1e13` (`v0.3`)** | Zero-variance (constant) targets yield `ln(0) = -inf` and `NaN` gradients; `1e-50` or `1e13` targets underflow/overflow `var` or suffer cancellation in `y - mu`. | Shift-invariant rescaled variance initialization handles constant/zero-variance targets (`log_sigma` bounded in `[NORMAL_NLL_LOG_SIGMA_MIN, NORMAL_NLL_LOG_SIGMA_MAX] = [-15.0, 15.0]`), `1e-50` micro-scales, and `1e13` macro-offsets without overflow or `NaN`; enforces `NORMAL_NLL_MU_HESS_FLOOR = 1e-16` and `NORMAL_NLL_LOG_SIGMA_HESS_FLOOR = 1e-2`. |
| **`MultiRMSE` / `MultiQuantile` vector-leaf boundaries (`v0.3`)** | Duplicate, unsorted, or out-of-`(0, 1)` alphas or mismatched `K` target columns silently corrupt quantiles or panic. | Fail-closed config and shape validation; per-output regularized weighted-quantile leaf renewal over contiguous `VectorLeaf` slabs with `0`-ULP `1T == NT` parity. |
| **Custom `Objective` with omitted `EvalSet` metric (`#19`, `v0.3`)** | Silently evaluating a default built-in metric (e.g., RMSE) against a custom objective misleads early stopping. | Fail-closed guard rejects `EvalSet` with `metric: None` whenever `custom_objective.is_some()` via `ArborError::InvalidConfig`; custom objectives can also opt out of incompatible configs via `Objective::validate_config`. |
| **Regularized / clamped split gain mismatch** | Using unconstrained `G^2 / (H + λ)` when `max_delta_step`, `path_smooth`, or monotone clamping changes `w*` produces phantom positive gains. | Evaluates exact `-2 * obj(w) = -(2 G w + (H + λ) w^2 + 2 α |w|)` at the actual clamped/smoothed weight and rejects noise `<= min_split_gain.max(64 * EPS * |J_parent|)`. |
| **Categorical quantized-vs-raw bitset mismatch** | Rare-folded, inactive, unseen, negative, or `NaN` categories route one way during quantized training and the opposite way during raw-float inference. | Complement-aware bitset encoding (`0`-init + set Left when `!default_left`; `!0`-init + clear Right when `default_left`) guarantees `0`-ULP parity between quantized split evaluation and raw-float `FlatTree`/`ObliviousTree` inference. |
| **`L1` / `Quantile` / `Mape` + monotone constraints** | Upstream engines either skip leaf renewal or abort (`Log::Fatal`) when combining quantile/median renewal with monotone constraints. | Exact zero-allocation regularized weighted quantile/median leaf solver clamps against propagated `[min_bound, max_bound]` intervals, verified to `0 / 10,000` global monotonicity violations. |
| **Overflow in `exp(f)` / `sigmoid(f)` / `LambdaRank` gain** | `exp(800)` overflows to `+inf`, producing `NaN` gradients; large relevance labels overflow `2^y - 1`. | Branch-split numerically stable `sigmoid_f64` / `sigmoid_pair_f64`, explicit `POISSON_SCORE_CLAMP = 50.0` / `TWEEDIE_SCORE_CLAMP = 50.0`, `BINARY_LOGLOSS_HESS_FLOOR = 1e-16` / `GLM_HESS_FLOOR = 1e-16`, and `LAMBDARANK_MAX_RELEVANCE = 30`. |
| **GOSS tie sensitivity** | `select_nth_unstable` breaks equal-`|grad|` ties arbitrarily across platforms/threads. | Tie-immune deterministic `O(N)` partition ordering ensures `1T == NT` bit identity even when all gradients tie. |

---

## 4. Forest Ensembles, Custom Substrates & Isolation Forest (`arborsum-forest`)

| Boundary Condition | Failure Mode in Naive Engines | ArborSum Guarantee & Mechanism |
| --- | --- | --- |
| **$10^8$–$10^{13}$-shifted regression targets (MSE cancellation)** | Naive $S_L^2/W_L + S_R^2/W_R - S_P^2/W_P$ suffers complete catastrophic cancellation at large offsets, producing negative or garbage split gains. | Targets are centered by exact `f64` global weighted mean $\bar{y}_0$ prior to packing, and MSE gain uses factored $\Delta I = \frac{W_L W_R}{W_{\text{root}} W_P}(\mu_L - \mu_R)^2 \ge 0$ with root-variance-relative noise floors, yielding identical split structure across `1e-50..1e13`. |
| **Bootstrap duplicate indices breaking sparse/partition scans** | Unordered bootstrap draws violate ascending-index invariants of `DataPartition` and sparse kernels. | One $O(N)$ counting-sort pass expands multinomial multiplicities into monotone non-decreasing `DoubleIndexBuf` slices while keeping `base_gh` immutable. |
| **OOB leakage or non-deterministic accumulation** | Tree-parallel atomic accumulation into shared OOB buffers depends on thread completion order. | Compact `QuantTree`s are evaluated row-parallel in strict ascending tree order `t = 0..T`, achieving `0`-ULP `1T == NT` OOB predictions and zero in-bag leakage. |
| **Clustered / paired honest sampling overlap (`v0.3`)** | Cluster members leaking across honest $I_1$/$I_2$ splits or outer half-samples invalidates downstream grouped estimators. | `SamplingStrategy::Clustered` enforces zero cluster overlap across $I_1$/$I_2$ and shared outer half-sample containment across `paired_group_size` groups (`TreeGroupProvenance`), with `0`-ULP `1T == NT` determinism. |
| **CSR weighted quantiles (`weighted_quantiles_into`, `v0.3`)** | Duplicate targets, extreme weight ratios, or `1.0 ± 2e-16` floating-point row sums shift quantile boundaries or fail edge alphas. | Rejects non-finite targets and invalid alphas fail-closed; matches an independent dense/rational weighted order-statistic oracle across duplicate values, extreme weights, and `1.0 ± 2e-16` row sums with `0`-ULP `1T == NT == seq` parity. |
| **Small-$n$ Isolation Forest $c(n)$ approximation error** | Liu et al.'s asymptotic $2(\ln(n-1) + \gamma) - 2(n-1)/n$ has `27.6%` error at $n = 3$. | Exact 65-entry compile-time Kahan-summed `HARMONIC_LUT` for $k \le 64$ + 5-term Euler-Maclaurin expansion for $k > 64$ (`< 1e-15` relative error for all $n \in [1, u32::\text{MAX}]$, exact $c(3) = 5/3$). |
| **Quantization clipping of extreme Isolation Forest outliers** | 255-bin quantile binning merges an extreme outlier ($x = 10^6$) into the top bin alongside normal tails. | `IsolationForest` operates directly on raw `f64` subsample slices with overflow-safe `safe_uniform_split(min, max, u)` satisfying `min <= p < max`. |

---

## 5. TreeSHAP Interpretability (`arborsum-shap`)

| Boundary Condition | Failure Mode in Naive Engines | ArborSum Guarantee & Mechanism |
| --- | --- | --- |
| **Empty symmetric oblivious cells (`0.5 / 0.5` zero-cover soundness, `v0.3`)** | Symmetric `ObliviousTree`s naturally produce empty cells (`sample_count == 0, sum_hess == 0.0`); dividing `0 / 0` yields `NaN` ratios or breaks dummy-feature cancellation when a row routes into an empty subtree. | `compile_oblivious_with_leaf_covers` validates `sample_count == 0 => sum_hess == 0.0`, propagates leaf covers bottom-up across the implicit complete binary tree, and assigns exact symmetric `0.5 / 0.5` ratios to zero-cover internal subtrees while the parent edge entering the dead branch retains `z_e = 0.0`. Preserves shift-invariance, dummy cancellation, Efficiency (`~1e-15`), and `Linear == PathDependent` parity (`~1e-15`). |
| **Repeated features along a root-to-leaf path** | Treating two splits on feature $j$ along the same path as independent features violates Efficiency and Shapley axioms. | Both `PathDependent` (`UNWIND + EXTEND` on immutable per-depth frames) and `Linear` (feature occurrence tracking + analytical hot-to-cold divergence edge cancellation) coalesce repeated features exactly across both `FlatTree` and `ObliviousTree`. |
| **Division by `zero_fraction == 0.0`** | Standard Lundberg `UNWIND` divides by `z_k` (`zero_fraction`), producing `NaN` when a branch has zero cover. | Unscaled polynomial recurrence in `path_dependent.rs` eliminates all divisions by `z_k` in both `EXTEND` and leaf `UNWIND_SUM`, pruning zero-weight branches cleanly. |
| **Vandermonde conditioning blowup in Linear TreeSHAP** | Polynomial interpolation on Chebyshev/equispaced nodes suffers $\kappa(V_D) \sim 2^{2D}$ instability on deep trees ($D \ge 16$). | `linear.rs` replaces Vandermonde inversion with exact positive-weight Gauss-Legendre quadrature on $[0, 1]$ ($\kappa = \sum |w_q| / \sum w_q = 1.0$ across all depths $D \ge 1$), using compile-time 53-bit exact tables up to $D = 64$ and dynamic rules for $D > 64$ (verified at `D = 72, 96` to `~2e-16` Efficiency error). |
| **`stats == None` ensembles (XGBoost `.json` imports)** | Path-dependent TreeSHAP panics or silently assumes uniform 50/50 split covers. | `TreeShapExplainer::from_ensemble` rejects `stats == None` with explicit `ArborError::InvalidData`; callers choose either exact `InterventionalTreeShapExplainer` or `TreeShapExplainer::from_background_cover` for empirical cover calibration. |
| **Buffer-size integer overflow** | Computing `n_rows * K * (p * p + 1)` silently wraps `usize`. | `ShapOutputLayout` and `ShapInteractionLayout` use `checked_add`/`checked_mul` and reject zero dimensions or overflow via `ArborError::InvalidConfig`. |

---

## 6. Model Codecs & Untrusted Input Hardening (`arborsum-core::io`, `arborsum-gbdt::io`)

| Boundary Condition | Failure Mode in Naive Parsers | ArborSum Guarantee & Mechanism |
| --- | --- | --- |
| **OOM-bomb binary headers (`num_trees = u32::MAX` or `oblivious depth > 16`)** | `Vec::with_capacity(num_trees)` or `1usize << depth` aborts/overflows on a malicious payload (even with valid CRC-32). | Every pre-allocation validates `depth <= MAX_OBLIVIOUS_DEPTH (16)` and `count * MIN_RECORD_BYTES <= reader.remaining()` via `checked_mul` before allocating, plus full IEEE 802.3 CRC-32 verification, strict v3 flag masks, and trailing-byte rejection (with v1/v2 backward-compatible decode). |
| **Deeply nested or non-RFC-8259 JSON** | Stack overflow on `[[[...]]]` or silent acceptance of `NaN`, `Infinity`, trailing commas, or lone UTF-16 surrogates. | Iterative/bounded pure-Rust parser enforces `MAX_JSON_DEPTH = 64`, strict RFC-8259 grammar, valid UTF-16 surrogate-pair decoding, exact `leaf_values` length checks, and `0`-ULP shortest round-trip `f64` formatting (preserving `-0.0`). |
| **LightGBM `decision_type` `MissingType::{None, Zero, NaN}`** | Ignoring `MissingType::None` (`NaN -> 0.0 <= threshold`) or `MissingType::Zero` (`|val| <= 1e-35f`) causes subtle inference divergence. | Full truth-table decoding into `TreeNode::FLAG_ZERO_AS_MISSING` and exact `default_left` resolution; explicit rejection of unsupported linear trees, custom sigmoid scales, or incompatible vector-leaf/oblivious exports. |
| **XGBoost strict `<`, `base_score` link, and right-going categorical bitsets** | Using `<=` instead of `<` flips boundary rows; reading `base_weights` instead of `split_conditions * weight_drop` mis-scales leaves; inverting categorical bitsets breaks unseen/negative routing. | Exact `TreeNode::FLAG_STRICT_LT` and `TreeNode::FLAG_CAT_RIGHT_BITSET` on import; provably exact `f32::next_up()` and child-swap transforms on export; exact `ProbToMargin` / `MarginToProb` `base_score` link conversion. |
