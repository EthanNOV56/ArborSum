# External Oracle & Cross-Ecosystem Rival Environments

This directory holds the standalone external drivers used by `arborsum-bench` (`publish = false`). Production crates (`arborsum-core`, `arborsum-gbdt`, `arborsum-forest`, `arborsum-shap`, `arborsum`) remain pure Rust with zero Python, R, or C/C++ dependencies.

## 1. Python Rivals (`bench-rivals` & `bench-rivals-ext`)

Managed declaratively via [`pyproject.toml`](pyproject.toml), [`.python-version`](.python-version), and [`uv.lock`](uv.lock). The local `.venv/` directory is gitignored.

- **Core rivals** (`lightgbm`, `xgboost`, `catboost`, `scikit-learn`, `shap` for `bench-rivals` and `bench-rivals-ext --suite real|scale`):

  ```sh
  uv sync --project crates/arborsum-bench/tools --frozen
  ```

- **Extended inference rivals** (adds `onnxruntime`, `onnxmltools`, `skl2onnx`, `ydf`, `treelite`, `tl2cgen`, `lleaves`, `llvmlite` for `bench-rivals-ext --suite inference`):

  ```sh
  uv sync --project crates/arborsum-bench/tools --frozen --extra ext
  ```

- **Run benchmarks with the synced environment** (no hardcoded paths — pass `--python-bin` or set `ARBORSUM_BENCH_PYTHON`):

  ```sh
  export ARBORSUM_BENCH_PYTHON="$PWD/crates/arborsum-bench/tools/.venv/bin/python"

  just bench-rivals --suite all --scale smoke --threads 4
  just bench-rivals-ext --suite all --scale smoke --threads 4 --data-dir "${ARBORSUM_BENCH_DATA_DIR:-/tmp/arborsum-bench-data}"
  ```

## 2. R Forest Rivals (`bench-r-rivals`)

[`rival_r_driver.R`](rival_r_driver.R) compares `arborsum-forest` against `ranger` and `grf` (with `jsonlite` for structured IPC):

```sh
Rscript -e 'install.packages(c("jsonlite", "ranger", "grf"), repos = "https://cloud.r-project.org")'
just bench-r-rivals --suite all --scale smoke --threads 4
```

To use an isolated R library path instead of the default user library, pass `--r-libs-dir <DIR>` or set `ARBORSUM_BENCH_R_LIBS`. Override the `Rscript` executable via `--rscript-bin` or `ARBORSUM_BENCH_RSCRIPT`.

## 3. Native C++ Oracles (`oracle-compare`, `bench-m3`–`bench-m6`)

- **LightGBM CLI (`lightgbm`):** Place the release `lightgbm` binary on `PATH`, or pass `--lightgbm-bin` / set `ARBORSUM_LIGHTGBM_BIN`.
- **XGBoost C-API driver ([`xgb_oracle.cpp`](xgb_oracle.cpp)):** Compile against `libxgboost` (`-std=c++17 -O3 -lxgboost`), place `xgb_oracle` on `PATH`, or pass `--xgboost-bin` / set `ARBORSUM_XGBOOST_BIN`.
