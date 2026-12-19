# Algorithm References

This section documents the mathematical formulations, memory layouts, SIMD strategies, complexity bounds, and numerical-stability mechanisms underlying ArborSum (`v0.1.1`).

| Document | Scope & Topics |
| --- | --- |
| [**Parallel Runtime, Scratch Arenas & Sample Partitioning**](parallel-arena-and-partition.md) | `CpuTopology` L3-ring discovery, spin-then-park `ThreadPool`, 64B/128B aligned arenas, branchless scalar & AVX2 8-wide LUT-compress `DataPartition`, deterministic vs fast partitioning. |
| [**Quantization, Exclusive Feature Bundling & Row-Wise Cost Model**](binning-efb-and-cost-model.md) | IEEE-754 midpoint arithmetic, Algorithm R `ReservoirSampler`, two-pass streaming quantization, polymorphic `FeatureColumn` (`DenseU4`/`U8`/`U16`/`Sparse`), deterministic EFB graph coloring & profitability guard, `RowMajorMultiValBin` & L1-dTLB cost model. |
| [**Histogram SIMD Kernels & GBDT Objectives / Split Finding**](histogram-simd-and-gbdt-objectives.md) | 4-buffer stack-unrolled dense & 3-tier sparse histogram builders, squared-guard AVX2 subtraction (`2^20`), all 9 GBDT objectives + regularized weighted quantile leaf solver, exact `-2 * obj(w)` split gain, Fisher categorical partitioning, GOSS, monotone & interaction constraints. |
| [**Model Interoperability Codecs & Branchless CPU Inference**](interop-and-branchless-inference.md) | `.arbor` v1 binary framing & IEEE CRC-32, pure-Rust RFC-8259 JSON, LightGBM v4 `.txt` & XGBoost v3.5.0 `.json` semantic mappings, safe `FlatArrayTree<6>`, 8-row deep ILP, and `ColMajor` stack-tile transpose inference. |
| [**Forest Ensembles, Isolation Forest & Exact TreeSHAP**](forest-and-treeshap.md) | Centered MSE & factored Gini/Entropy split gains, monotone `DoubleIndexBuf` bootstrapping, adaptive `mtry` vs subtraction, `0`-ULP OOB, continuous Isolation Forest with harmonic LUT + Euler-Maclaurin $c(n)$, Gauss-Legendre Linear TreeSHAP, division-free Path-Dependent TreeSHAP, pairwise interactions, and Interventional TreeSHAP. |
