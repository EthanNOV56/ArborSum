# ArborSum Benchmarks & Hardware Provenance (`v0.3.0`)

Every benchmark number in this document is measured directly from quiet, serialized `--release` runs (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `repeats = 3`, `seed = 42`) with full hardware, OS, compiler, and ISA provenance recorded.

> **Strict Platform Separation:** Numbers from **Platform 1 (`x86_64` Linux, AVX2)** and **Platform 2 (`x86_64` Windows, Full AVX-512)** are never mixed into a single ratio. Compare rivals strictly within Platform 1, and compare `v0.3.0` Wave-1..6D AVX-512 & LinearSpan `0.1.6` progressions strictly within Platform 2.

---

## 1. Platform 1 — Cross-Ecosystem Rival Suite (`x86_64` Linux, AVX2)

### Hardware & Software Provenance
- **CPU:** `Intel(R) Core(TM) Ultra 9 285H` (`16C / 16T`, `smt=off`):
  - `6 P-cores @ 5.4 GHz` (`48 KiB` L1d / `3 MiB` L2 per core)
  - `8 E-cores @ 4.5 GHz` (`32 KiB` L1d / `2×4 MiB` shared L2)
  - `2 LP-E cores @ 2.5 GHz` (`2 MiB` shared L2, outside L3; excluded by `CpuTopology` so default `NT = 14` L3-coherent CPUs `0–13`)
  - `24 MiB` shared L3 cache across CPUs `0–13`
- **Memory & Power:** `30.3 GiB` RAM · `governor = powersave` · `EPP = performance`
- **OS & Toolchain:** `Ubuntu 26.04.1 LTS` · `Linux 7.0.0-56-generic` · `glibc 2.43` · `rustc 1.100.0 (0ef1bc386 2026-11-09)` / `LLVM 23.1.5`
- **SIMD Runtime:** `[sse4.2, avx2, fma]` (no AVX-512 on this host)
- **Measured Baseline Commit:** `git a63b2e6` / `34618f2` (`v0.3.0` pre-AVX-512 Linux rival baseline across `bench-v02`, `bench-rivals`, `bench-rivals-ext`, and `bench-r-rivals`)
- **Live Rival Versions:** LightGBM `4.7.0`, XGBoost `3.4.1`, CatBoost `1.2.10`, scikit-learn `1.10.0`, `shap` `0.54.1`, ONNX Runtime `1.32.0`, `lleaves` `1.3.0`, Treelite `4.8.1` / `tl2cgen` `1.0.0`, YDF `0.17.0`, R `4.5.2` (`ranger 0.18.0`, `grf 2.6.1`).

### Summary Results (`1T` / `14T`, `repeats = 3`)

| Domain | Workload | ArborSum (`a63b2e6`, AVX2) | Rival Comparison | Full Breakdown |
| :--- | :--- | :--- | :--- | :--- |
| **GBDT Scale & RSS** | `1M × 32` `L2` / `Binary` (`14T`) | `699.3 ms` (`L2`) · `804.1 ms` (`Binary`) | `2.1×–7.7×` faster than rivals; `1T` peak RSS `134.1 MiB` (`~2×–2.5×` lower) | [Reproducibility Manifest §4](verification/reproducibility-manifest.md#4-large-scale-synthetic-gbdt-scaling--isolated-peak-rss-bench-rivals-ext-suite-3-34618f2) |
| **GBDT Real Datasets** | Covertype `mc-7` `Oblivious VL` / `LeafWise` (`14T`) | `699.3 ms` (`Oblivious VL`) · `1,834.8 ms` (`LeafWise`) | `1.48×` faster than CatBoost (`1,038 ms`); `LeafWise` beats LightGBM (`1,858 ms`) & XGBoost (`2,280 ms`) | [Cross-Ecosystem Parity §2.2](verification/cross-ecosystem-parity.md#22-real-world-public-datasets-bench-rivals-ext-suite-2-a63b2e6) |
| **GBDT Objectives** | `NormalNLL` (`1T`) · `Multi-Class OvA K=4` (`14T`) | `230.4 ms` (`NormalNLL`) · `61.19 ms` (`OvA`) | Beats CatBoost `NormalNLL` (`282.2 ms`); `6.17×` `14T` scaling on `OvA` | [Cross-Ecosystem Parity §2.1](verification/cross-ecosystem-parity.md#21-synthetic-cross-ecosystem-suite-bench-rivals-suite-1a-34618f2) |
| **CPU Inference** | `B=1` `Oblivious d=6` · `B=64` `FlatTree` · `100k` (`14T`) | `0.410 µs` (`B=1`) · `21.35 µs` (`B=64`) · `3.24 ms` (`30.9 Mrows/s`) | `236×` faster than CatBoost at `B=1`; beats `lleaves` JIT (`27.69 µs`) at `B=64`; `cal-l2`/`huber`/`quantile90` `#1` (`0.285–0.302 ms`) | [Reproducibility Manifest §3](verification/reproducibility-manifest.md#3-four-regime-inference-serving-benchmarks-bench-rivals-ext-suite-1-34618f2) |
| **Leaf Routing & Binning** | `predict_leaf_matrix_into` · `push_pass1` (`14T`) | `0.348 ms` (`115.0 Mrows/s`) · `1.20–1.44 ms` (`2.89–3.47 Gcells/s`) | `5.04×` leaf-matrix NT speedup; `6.94×–8.26×` zero-fault streaming reservoir scaling | [Reproducibility Manifest §2](verification/reproducibility-manifest.md#2-tier-a-regression-benchmarks-bench-v02-34618f2-1t--14t) |
| **Forests & R Rivals** | `Exact ExtraTrees` (`8k`/`50k`) · `Honest RF` · `SparseKernelWeights` (`14T`) | `33.9 ms` (`Honest RF`) · `3.23 ms` (`309.7 kQ/s` kernel weights) | `17.3×–21.5×` faster than R `ranger` with lower RMSE (`-0.83%`/`-1.54%`); `5.53×` train / `34.6×` pred / **`20.21×`** kernel weights vs R `grf`; `19.9×` vs `sklearn` `cal-rf` pred | [Cross-Ecosystem Parity §3](verification/cross-ecosystem-parity.md#3-forest-ensembles-vs-scikit-learn-r-ranger--r-grf) |
| **TreeSHAP** | `Linear` · `PathDependent` · `Interventional (bg=64)` · `Interactions` · `Oblivious VL K=4` (`14T`) | `0.44 ms` · `0.54 ms` · `1.22 ms` · `2.18 ms` · `1.97 ms` | `1.80×` (`Linear`), `1.43×` (`PathDependent`), **`168.8×`** (`Interventional`), **`18.4×`** `1T` (`Interactions`) vs `shap-cpp`; **`17.2×`** vs CatBoost (`Oblivious VL`) | [Cross-Ecosystem Parity §4](verification/cross-ecosystem-parity.md#4-treeshap-parity--speed-vs-shap-lightgbm-xgboost--catboost) |

---

## 2. Platform 2 — Complex-Scenario AVX-512 & Wave-6 Roofline Suite (`x86_64` Windows, Full AVX-512)

### Hardware & Software Provenance
- **CPU:** `AMD Ryzen 7 7800X3D` (`8C / 16T`, `2-way SMT`, single CCD, zero AVX-512 downclocking):
  - `8 × 32 KiB` L1d cache (`16 KiB/thread` effective under 2-way SMT)
  - `8 × 1 MiB` private L2 cache (`8 MiB` total)
  - `96 MiB` unified 3D V-Cache L3 (`16` L3-coherent logical CPUs `0–15`)
- **Memory:** `31.10 GiB` DDR5 RAM
- **OS & Toolchain:** `Windows 11` (`x86_64-pc-windows-msvc`) · `rustc 1.100.1 (20ddd0171 2026-11-25)` · `--release` (`opt-level = 3`, `lto = "thin"`, `codegen-units = 1`)
- **SIMD Runtime:** `[sse4.2, avx2, fma, avx512f, avx512dq, avx512bw, avx512vl, avx512vnni, avx512vpopcntdq]`
- **Host-Load Pre-Flight Gate (`bench-complex`):** Every timed run below passed the mandatory pre-flight gate without `--allow-loaded` (`avg CPU < 15%`, `max CPU < 25%`, `free RAM >= 6.0 GiB`, `valid_for_ab = true`, `all_internal_zero_ulp = true`):
  - `5d10812` (pre-AVX-512 `bench-complex` baseline, `ls 0.1.5`): `avg = 10.7%`, `max = 13.1%`, `free RAM >= 20.0 GiB`
  - `258f2bf` (Wave-5B AVX-512 core kernels, `ls 0.1.5`): `avg = 2.9%`, `max = 3.3%`, `free RAM = 20.44 GiB`
  - `c9be954` (Wave-6D Roofline breakthroughs, `ls 0.1.5`): `avg = 4.7%`, `max = 7.5%`, `free RAM = 20.01 GiB`
  - `c9be954` + `LinearSpan 0.1.6` (`78883e6`, quiet `s4,s5,s6,s8` A/B): pre-run `avg = 3.5%`, `max = 3.7%`, `free RAM = 19.01 GiB`; post-run `avg = 5.3%`
  - `92345ec` (post-Wave-6D baseline, `ls 0.1.6`): `avg = 3.6%`, `max = 3.6%`, `free RAM = 15.77 GiB`
  - `8f90980` (`#21`/`#25`/`#26`/`#27` + `S9`/`S10`, `ls 0.1.6`, `--features arborsum-bench/rayon`): `avg = 4.7%`, `max = 5.6%`, `free RAM = 15.53 GiB`

### 2.1 `bench-complex --scale standard` Progression (`5d10812` → `258f2bf` → `c9be954`, `LinearSpan 0.1.5`)

The `bench-complex` S1–S8 suite specifically tests LLC-exceeding (`> 128 MiB` raw working set) mixed dense/sparse/NaN/categorical GBDT to defeat `96 MiB` 3D V-Cache masking, high-class `K ∈ {7, 20}` + `18% NaN` training, transcendental objectives, deep `d = 12, 16` forests, 4-regime inference + power-of-2 `ColMajor` stride aliasing (`65536` vs `65537`), complex TreeSHAP mixes, end-to-end composite pipelines, and `0`-ULP S8 cross-ISA determinism canaries.

| Scenario / Case | Metric | `5d10812` (Pre-AVX-512) | `258f2bf` (Wave-5B) | `c9be954` (Wave-6D) | `c9b` vs `5d1` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **S1** LLC `300k × 256` (`293 MiB` raw, `20T`) | `1T` / `8T` / `16T` det (`16T` nd) | `6825 / 2293 / 2639 (2704) ms` | `6714 / 2123 / 2364 (2196) ms` | **`6530 / 2030 / 2216 (2215) ms`** | **`1.05× / 1.13× / 1.19× (1.22×)`** |
| **S2** `k7-oblivious-sep` (`18% NaN`) | NT det | `452.9 ms` | `601.3 ms` | **`171.1 ms`** | **`2.65×`** |
| **S2** `k7-oblivious-vl` (`18% NaN`) | `1T` / `NT` det (`NT` nd) | `1228.3 / 347.1 (305.1) ms` | `1138.4 / 211.9 (239.6) ms` | **`359.6 / 76.4 (80.1) ms`** | **`3.42× / 4.54× (3.81×)`** |
| **S2** `k20-oblivious-sep` / `vl` (`18% NaN`) | NT det (`vl` 1T) | `1717.5 / 720.0 (4227) ms` | `1050.4 / 584.6 (3122) ms` | **`689.5 / 265.2 (996) ms`** | **`2.49× / 2.72× (4.24×)`** |
| **S2** `k7` / `k20-flattree-vl` (`18% NaN`) | `1T` (`NT`) | `771 (145) / 2967 (634) ms` | `342 (63.3) / 745 (168.6) ms` | **`364 (72.6) / 853 (212.6) ms`** | **`2.12× (2.00×) / 3.48× (2.98×)`** |
| **S3** `poisson` / `lambdarank-ndcg5` | NT fit | `180.4 / 81.3 ms` | `65.4 / 96.9 ms` | **`61.4 / 71.1 ms`** | **`2.94× / 1.14×`** |
| **S3** `normal-nll-oblivious-vl` | `1T` / `NT` fit (`Pred` NT) | `723.6 / 175.0 (0.86) ms` | `674.6 / 111.6 (0.34) ms` | **`317.9 / 66.5 (0.42) ms`** | **`2.28× / 2.63× (2.05×)`** |
| **S3** `softmax-k7` / `gamma` / `tweedie-p15` | NT fit | `347.4 / 122.0 / 100.5 ms` | `134.4 / 90.1 / 65.2 ms` | **`148.1 / 97.6 / 80.2 ms`** | **`2.35× / 1.25× / 1.25×`** |
| **S4** `et-d16` Pred RM / CM (`4090` leaves) | `1T` / `NT` / `CM` NT | `2.32 / 1.37 / 1.39 ms` | `2.87 / 1.48 / 1.37 ms` | **`1.18 / 0.38 / 0.32 ms`** | **`1.97× / 3.61× / 4.34×`** |
| **S4** `rf-mc-k3` / `k7-nan18` (`18% NaN`) | `1T` (`NT`) | `383.7 (85.9) / 585.4 (132.7) ms` | `357.9 (74.4) / 575.4 (117.6) ms` | **`205.6 (28.4) / 308.2 (42.8) ms`** | **`1.87× (3.02×) / 1.90× (3.10×)`** |
| **S4** `sparse-kernel-weights` / `weighted-quantiles` | NT | `1.38 / 1.80 ms` | `1.26 / 0.84 ms` | **`0.45 / 0.89 ms`** | **`3.07× / 2.02×`** |
| **S5** `flat-d6` (`64t, P=32`) | `B=1` / `32` / `64` / `100k` NT | `1.55 / 17.4 / 26.4 µs / 3.05 ms` | `1.49 / 16.1 / 24.7 µs / 2.69 ms` | **`0.83 / 7.5 / 13.3 µs / 2.61 ms`** (`38.3 Mr/s`) | **`1.87× / 2.32× / 1.98× / 1.17×`** |
| **S5** `flat-lw-d12` (`64t, P=32`) | `B=1` / `32` / `64` / `100k` NT | `2.34 / 26.1 / 49.3 µs / 8.97 ms` | `2.34 / 25.4 / 49.0 µs / 8.17 ms` | **`1.66 / 20.4 / 39.1 µs / 7.87 ms`** | **`1.41× / 1.28× / 1.26× / 1.14×`** |
| **S5** `oblivious-d6` (`64t, P=32`) | `B=8` / `32` / `64` / `CM 65536` NT | `2.7 / 6.1 / 9.8 µs / 0.646 ms` | `2.7 / 4.0 / 5.5 µs / 0.415 ms` | **`1.9 / 2.7 / 4.6 µs / 0.393 ms`** (`166.8 Mr/s`) | **`1.42× / 2.26× / 2.13× / 1.64×`** |
| **S5** `oblivious-d6-vl-k7` (`48t, K=7`) | `B=1` / `32` / `64` / `100k` NT | `2.80 / 7.7 / 14.2 µs / 3.03 ms` | `0.61 / 5.9 / 9.4 µs / 2.95 ms` | **`0.61 / 5.3 / 9.7 µs / 1.75 ms`** (`57.2 Mr/s`) | **`4.59× / 1.45× / 1.46× / 1.73×`** |
| **S5** `LeafMatrix flat-lw-d12` (`32768×64`) | Seq / Par NT | `44.92 / 5.18 ms` | `43.92 / 6.69 ms` | **`23.27 / 3.11 ms`** | **`1.93× / 1.67×`** |
| **S6** `path-dependent-flat-d6` / `deep-linear-d72` | NT (`µs/row`) | `0.99 (3.88) / 1.33 (10.38) ms` | `0.99 (3.87) / 0.75 (5.89) ms` | **`0.47 (1.85) / 0.86 (6.73) ms`** | **`2.11× / 1.55×`** |
| **S6** `oblivious-vl-k7-lin` / `pd` | `1T` (`NT`) | `16.7 (2.40) / 30.6 (4.78) ms` | `14.7 (2.16) / 18.0 (2.77) ms` | **`7.71 (0.98) / 17.6 (2.73) ms`** | **`2.17× (2.45×) / 1.74× (1.75×)`** |
| **S7** Composite Pipeline (`40k × 32`) | Total (`quant`/`fit`/`cont`/`SHAP`) | `314.5 (10.6/165.7/136.9/0.47) ms` | `274.4 (10.7/159.5/102.3/1.04) ms` | **`210.8 (6.5/99.0/104.3/0.43) ms`** | **`1.49×`** |

### 2.2 Quiet-Host `LinearSpan 0.1.5 → 0.1.6` A/B on `c9be954` (`s4,s5,s6,s8`, `pre CPU 3.5% → post CPU 5.3%`)

All `5/5` S8 cross-ISA determinism canaries and all `64/64` checksums are **`100%` `0`-ULP bit-identical** between `LinearSpan 0.1.5` and `0.1.6`:

| Scenario / Case | Metric | `c9be954 + ls 0.1.5` | `c9be954 + ls 0.1.6` | Speedup |
| :--- | :--- | ---: | ---: | ---: |
| **S4** `et-d12` / `et-d16` | Fit NT / Pred RM NT | `20.16 ms` / `0.38 ms` | **`18.31 ms` / `0.34 ms`** | **`1.10×` / `1.12×`** |
| **S4** `weighted-quantiles-into` | NT (`1024q × 5α`) | `0.89 ms` | **`0.82 ms`** | **`1.09×`** |
| **S5** `ColMajor 65536` `flat-lw-d12` | NT (`65536/65537` ratio) | `6.879 ms` (`1.274×`) | **`4.969 ms` (`0.917×`)** | **`1.38×`** (aliasing eliminated) |
| **S5** `oblivious-d6` RM | `B=8` / `32` / `64` / `100k` Seq | `2.4 / 2.9 / 4.8 µs / 8.53 ms` | **`1.8 / 2.6 / 4.2 µs / 8.14 ms`** | **`1.33× / 1.12× / 1.14× / 1.05×`** |
| **S5** `oblivious-d6-vl-k7` RM | `B=32` / `64` Par NT | `5.3 / 9.7 µs` | **`4.8 / 8.7 µs`** | **`1.10× / 1.11×`** |
| **S5** `flat-d6` / `flat-lw-d12` RM | `B=32` / `64` / `100k` Seq | `7.5 / 13.3 µs / 21.34 ms` | **`7.3 / 12.8 µs / 20.61 ms`** | **`1.03× / 1.04× / 1.04×`** |
| **S6** `linear-flat-d6` | NT (`256r × 32t`) | `0.77 ms` (`3.00 µs/r`) | **`0.38 ms` (`1.48 µs/r`)** | **`2.03×`** |
| **S6** `oblivious-vl-k7-pd` | NT (`256r × 32t`) | `2.73 ms` (`10.68 µs/r`) | **`2.21 ms` (`8.62 µs/r`)** | **`1.24×`** |
| **S6** `interactions-p32` | NT (`64r, P=32`) | `0.51 ms` (`7.90 µs/r`) | **`0.48 ms` (`7.52 µs/r`)** | **`1.06×`** |

### 2.3 Quiet-Host `#21` / `#25` / `#26` / `#27` Progression (`92345ec` → `8f90980`, `LinearSpan 0.1.6`)

Verified quiet-host `--release` runs (`16T`, `repeats = 3`, `valid_for_ab = true`, `LinearSpan 0.1.6`) comparing post-Wave-6D baseline `92345ec` (`avg CPU = 3.6%`, `free RAM = 15.77 GiB`) against `8f90980` (`avg CPU = 4.7%`, `max CPU = 5.6%`, `free RAM = 15.53 GiB`). All **`5/5` S8 cross-ISA determinism canaries match bit-for-bit (`0`-ULP)**.

#### Key `bench-v02` Kernel & `S1`–`S8` Complex-Scenario Deltas (`92345ec` → `8f90980`, `ls 0.1.6`)

| Suite / Scenario | Case / Metric | `92345ec` (`ls 0.1.6`) | `8f90980` (`ls 0.1.6`) | Speedup / Note |
| :--- | :--- | ---: | ---: | :--- |
| **`bench-v02` 2e** | `predict_block_into` `row-major-f32` (`32768 × 32`, `64t`) `1T / NT` | `6.702 / 2.143 ms` (`3.13×`) | **`6.201 / 0.628 ms`** (**`9.87×`**) | **`3.41×` faster NT** (ZMM `16×16` transpose + pure-`cm_buf` gather) |
| **`bench-v02` 2e** | `predict_block_into` `col-major-f32-strided` `1T / NT` | `7.014 / 0.892 ms` (`7.86×`) | **`6.440 / 0.650 ms`** (**`9.91×`**) | **`1.37×` faster NT** |
| **`bench-v02` 2e** | `predict_block_into` `row-major-f64` `1T / NT` | `11.461 / 1.980 ms` (`5.79×`) | **`11.394 / 1.465 ms`** (**`7.78×`**) | **`1.35×` faster NT** |
| **`bench-v02` 2a** | `scan_unconstrained_numerical_split` `k=255` (`64` feats) `NT` | `147.5 ns/f` | **`82.5 ns/f`** | **`1.79×` faster NT** |
| **S1** `300k × 256` | `16T det` / `16T nondet` (`nondet/det` ratio) | `2202.1 / 2208.4 ms` (`1.003×`) | `2310.7 / 2276.6 ms` (**`0.985×`**) | `nondet` beats `det` at `16T`; `0`-ULP `1T == NT` `det` |
| **S2** `k20-flattree-vl` | `1T` / `NT det` (`vs separate-trees`) | `848.35 / 189.63 ms` | **`861.27 / 188.72 ms`** | `6.40×` vs `separate-trees`; `K_TILE = 4` L1d tile active |
| **S3** `normal-nll-flat-sep` | Fit `NT` | `147.46 ms` | **`130.89 ms`** | **`1.13×` faster** (non-fractional L2 row-tiling guard) |
| **S3** `normal-nll-oblivious-vl` | Pred `NT` | `0.88 ms` | **`0.35 ms`** | **`2.51×` faster** (SMT-aware tiling gate) |
| **S4** `et-d12` / `et-d16` | Fit `NT` / Pred RM `NT` | `22.23 / 0.40 ms` | **`18.22 / 0.33 ms`** | **`1.22×` / `1.21×` faster** |
| **S4** `rf-mc-k3` / `rf-mc-k7` | Fit `NT` | `27.29 / 39.61 ms` | **`25.66 / 37.12 ms`** | **`1.06×` / `1.07×`** (inline OOB `add_probs_in_place`) |
| **S4** `histogram-custom-mse` | Fit `NT` | `16.85 ms` | **`15.01 ms`** | **`1.12×` faster** (`7.74×` scaling) |
| **S5** `flat-d6` | `B=32` / `B=100k NT` | `7.4 µs / 2.592 ms` | **`6.7 µs / 1.925 ms`** (`52.0 Mr/s`) | **`1.10×` / `1.35×` faster** |
| **S5** `oblivious-d6` | `B=100k NT` | `2.362 ms` | **`1.907 ms`** (`52.5 Mr/s`) | **`1.24×` faster** |
| **S5** `oblivious-d6-vl-k7` | `B=100k NT` | `3.051 ms` | **`1.941 ms`** (`51.5 Mr/s`) | **`1.57×` faster** |
| **S6** `interventional-bg64` | `NT` (`µs/row`) | `1.73 ms` (`6.78`) | **`1.12 ms` (`4.39`)** | **`1.54×` faster** (`7.48×` scaling) |
| **S8** Cross-ISA Canaries | `5/5` `0`-ULP Digests | `5/5 PASS` | **`5/5 PASS` (exact)** | Bit-identical to `92345ec` |

#### S9: Cached-Pool Reuse, Small-Work Crossovers & Outer-Rayon 8-Fold Cross-Fitting (`#26`, `8f90980`, `ls 0.1.6`)

`P = 32`, `32` trees, `16T` (`repeats = 3`). Small batches (`N ∈ {100, 500}`) bypass pool acquisition completely (`would_parallelize_predict == false`), while warm cache reuse eliminates OS thread creation latency at crossover batches (`2.35×` predict at `N = 2000`, `3.55×` SHAP at `N = 100`):

| Batch `N` | Pred `Par?` | Pred Cold / Warm (ms) | Warm Speedup | SHAP `Par?` | SHAP Cold / Warm (ms) | Warm Speedup | `0`-ULP vs `*_seq_into` |
| ---: | :---: | :---: | ---: | :---: | :---: | ---: | :---: |
| `100` | `false` | `0.0154 / 0.0131` | `1.17×` | `true` | `0.4965 / 0.1400` | **`3.55×`** | **`true`** |
| `500` | `false` | `0.0657 / 0.0607` | `1.08×` | `true` | `0.8526 / 0.5688` | **`1.50×`** | **`true`** |
| `2000` | `true` | `0.3676 / 0.1566` | **`2.35×`** | `true` | `2.5975 / 2.9810` | `0.87×` | **`true`** |
| `10000` | `true` | `0.7389 / 0.4859` | **`1.52×`** | `true` | `10.923 / 10.724` | `1.02×` | **`true`** |

- **Outer `rayon::par_iter` 8-Fold Cross-Fitting** (`4096 × 24`, `16T`, `64` SHAP rows/fold; `GbdtBooster::fit` + `predict_block` + `TreeShapExplainer::explain_block`): Sequential `1T = 994.70 ms` → Outer Rayon Parallel = **`149.68 ms`** (**`6.65×`** wall-clock scaling on 8 physical cores), **`0`-ULP vs `1T` = `true`** (`pred = 076ddf4afc4c8c1d`, `shap = 12d45443ebb43cb6`).

#### S10: Extensible Multi-Channel Vector-Leaf Forests & Standalone L0 Primitives (`#21`/`#27`, `8f90980`, `ls 0.1.6`)

**`MultiChannelCustomForestBuilder` (`8000 × 32`, `32` trees, `max_depth = 8`, `2000` eval rows, `16T`):**

| Case | `C` | `dim` | `IS_NODE_INVARIANT` | Fit `1T / NT` (ms) | Scaling | Pred `NT` (ms) | `0`-ULP (`1T == NT`) |
| :--- | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| `mc-c2-dim2-inv` | `2` | `2` | `true` | `112.42 / 17.60` | **`6.39×`** | `0.458` | **`true`** |
| `mc-c8-dim8-inv` | `8` | `8` | `true` | `159.61 / 22.63` | **`7.05×`** | `0.433` | **`true`** |
| `mc-c8-dim8-node-dep` | `8` | `8` | `false` | `172.15 / 23.18` | **`7.43×`** | `0.440` | **`true`** |

*(Scaling `C = 2 → 8` (`4×` channels & leaf vector width) increases fit cost by only `1.29–1.42×` via unmasked AVX-512 width-decomposed `8 × f64` accumulation; `IS_NODE_INVARIANT = true` guarded sibling subtraction saves `~7.3%` `1T` CPU work at `C = 8`.)*

**Standalone L0 Primitives (`65536` rows, `32768` query rows × `16` tasks = `524,288` rows/pass, `16T`):**

| L0 Primitive | Scalar `1T` (ms) | `1T / NT` (ms) | `NT` Throughput (Mrows/s) | Scaling | `0`-ULP |
| :--- | ---: | :---: | ---: | ---: | :---: |
| `decode-dense-u4` | `-` | `0.484 / 0.093` | **`5,643.6`** | **`5.21×`** | **`true`** |
| `decode-dense-u8` | `-` | `0.348 / 0.044` | **`11,861.7`** | **`7.87×`** | **`true`** |
| `decode-sparse-u8` | `-` | `0.492 / 0.116` | **`4,539.3`** | **`4.26×`** | **`true`** |
| `decode-efb-subfeat` | `-` | `0.647 / 0.118` | **`4,454.4`** | **`5.50×`** | **`true`** |
| `partition-dense-u8` | `0.767` | `0.385 / 0.046` | **`11,299.3`** | **`8.30×`** (`1.99×` SIMD `1T`) | **`true`** |
| `partition-efb-subfeat` | `0.980` | `0.981 / 0.707`* | `741.1` | `1.39×`* | **`true`** |
| `split-stats-unweighted` | `1.018` | `0.888 / 0.665`* | `788.9` | `1.34×`* | **`true`** |
| `split-stats-weighted` | `1.770` | `1.999 / 0.856` | `612.1` | `2.33×` | **`true`** |

*\*Sub-millisecond (`~0.05–0.15 ms`) Windows `NT` passes can observe a `~0.5 ms` OS timer-tick wake spike when a worker parks between sub-cases.*

---

## 3. Reproducible CLI Commands

Run all timed benchmarks on an idle host (the `bench-complex` Host-Load Pre-Flight Gate automatically enforces `avg CPU < 15%`, `max CPU < 25%`, `free RAM >= 6 GiB` unless `--allow-loaded` is passed for non-timed diagnostics):

```sh
# Complex-scenario S1–S10 suite (with mandatory Host-Load Pre-Flight Gate; add --features arborsum-bench/rayon for outer-Rayon S9)
cargo run --release -p arborsum-bench --features arborsum-bench/rayon -- bench-complex --scale standard

# Tier-A core, GBDT, forest, and TreeSHAP regression benchmarks (1T & NT)
just bench-v02 --suite all --threads 14

# Cross-ecosystem Python rivals (LightGBM, XGBoost, CatBoost, scikit-learn, shap)
just bench-py-sync
just bench-rivals --suite all --threads 14

# Extended 4-regime inference, real datasets (California Housing, Covertype), and large-scale RSS
just bench-py-sync --extra ext
just bench-rivals-ext --suite all --threads 14

# R forest rivals (ranger, grf)
just bench-r-rivals --suite all --threads 14
```

---

## Related Documentation

- [Verification & Benchmarks Hub](verification/README.md)
- [Cross-Ecosystem Parity](verification/cross-ecosystem-parity.md)
- [Reproducibility Manifest](verification/reproducibility-manifest.md)
- [Benchmark & Numerical Parity Plan](developer/benchmark-plan.md)
- [ArborSum Architecture](ARCHITECTURE.md)
