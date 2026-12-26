#!/usr/bin/env python3
"""Extended cross-ecosystem rival driver for `arborsum-bench bench-rivals-ext`.

Covers three extended benchmark suites using exact IEEE-754 binary I/O and
portable out-of-repo dataset caching (zero hardcoded machine paths):

1. `inference` — 4-Regime Inference Comparison on IDENTICAL LightGBM `.txt` and
   XGBoost `.json` trees (plus matched depth-6 CatBoost) across:
   - LightGBM, XGBoost (`inplace_predict`), CatBoost
   - ONNX Runtime (`onnxmltools`), `lleaves` (LLVM JIT), Treelite `tl2cgen`
     (GCC-compiled C shared library), Treelite `gtil`, and YDF QuickScorer
   - Regime 1: B=1 online warm (`p50`, `p95`, `p99`, `mean` in us over >= 10k queries)
   - Regime 2: B in {8, 32, 64} micro-batch (us & Mrows/s at 1T)
   - Regime 3/4: B=100,000 offline large-batch (ms & Mrows/s at 1T & NT + parity)

2. `real` — Real-World Public Tabular Datasets (fixed deterministic 80/20 splits):
   - California Housing (`20,640 x 8`): L2, Huber(1.0), Quantile(0.9), RF, TreeSHAP
   - Covertype (`581,012 x 54`, 7-class): MulticlassSoftmax at NT

3. `scale` — Large-Scale Synthetic GBDT Scaling (`250k x 64` & `1M x 32`, L2 & Binary):
   - Isolated child-subprocess execution per `(workload, engine, threads)` so
     in-process `time.perf_counter()` excludes startup/I/O while OS `ru_maxrss`
     captures exact uncontaminated peak RSS.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import resource
import statistics
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable

# Prevent hidden BLAS/OpenMP oversubscription in numpy/scipy helpers before import.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np


def _load_f32(path: str, shape: tuple[int, ...]) -> np.ndarray:
    return np.fromfile(path, dtype=np.float32).reshape(shape)


def _save_f32(path: Path, arr: np.ndarray) -> str:
    np.ascontiguousarray(arr, dtype=np.float32).tofile(path)
    return str(path)


def _save_f64(path: Path, arr: np.ndarray) -> str:
    np.ascontiguousarray(arr, dtype=np.float64).tofile(path)
    return str(path)


def _time_median_ms(warmups: int, repeats: int, fn: Callable[[], Any]) -> tuple[float, Any]:
    out = None
    for _ in range(warmups):
        out = fn()
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        samples.append((time.perf_counter() - t0) * 1_000.0)
    return float(statistics.median(samples)), out


def _time_online_us(
    n_warmup: int,
    n_queries: int,
    fn_at: Callable[[int], Any],
) -> dict[str, float]:
    for i in range(n_warmup):
        fn_at(i)
    lat_ns = np.empty(n_queries, dtype=np.int64)
    pc = time.perf_counter_ns
    for i in range(n_queries):
        t0 = pc()
        fn_at(i)
        lat_ns[i] = pc() - t0
    lat_us = lat_ns.astype(np.float64) * 1e-3
    p50, p95, p99 = np.percentile(lat_us, [50.0, 95.0, 99.0])
    return {
        "p50_us": float(p50),
        "p95_us": float(p95),
        "p99_us": float(p99),
        "mean_us": float(np.mean(lat_us)),
    }


def _detect_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version.split()[0], "numpy": np.__version__}
    pkgs = [
        ("scipy", "scipy"),
        ("lightgbm", "lightgbm"),
        ("xgboost", "xgboost"),
        ("catboost", "catboost"),
        ("sklearn", "scikit-learn"),
        ("shap", "shap"),
        ("onnxruntime", "onnxruntime"),
        ("onnxmltools", "onnxmltools"),
        ("skl2onnx", "skl2onnx"),
        ("ydf", "ydf"),
        ("treelite", "treelite"),
        ("tl2cgen", "tl2cgen"),
        ("lleaves", "lleaves"),
        ("llvmlite", "llvmlite"),
    ]
    for mod_name, dist_name in pkgs:
        try:
            mod = __import__(mod_name)
            ver = getattr(mod, "__version__", None)
            if not ver:
                try:
                    ver = importlib.metadata.version(dist_name)
                except Exception:
                    ver = "installed"
            versions[mod_name] = str(ver)
        except Exception as exc:
            versions[mod_name] = f"unavailable ({type(exc).__name__})"
    return versions


def _self_peak_rss_kb() -> int:
    # Prefer Linux `/proc/self/status` VmHWM over `ru_maxrss` because `fork()+execve()`
    # inherits the parent's `ru_maxrss` high-water mark, whereas `VmHWM` resets on `execve()`.
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


# ============================================================================
# YDF Exact Tree Import Helpers (Zero Approximation vs LightGBM / XGBoost)
# ============================================================================


def _build_ydf_from_lgb(lgb_model: Any, x_sample: np.ndarray, y_sample: np.ndarray, n_cols: int) -> Any:
    import ydf
    from ydf.model.tree import Leaf, NonLeaf, NumericalHigherThanCondition, RegressionValue, Tree

    ds_tr = {f"f{i}": x_sample[:32, i] for i in range(n_cols)}
    ds_tr["y"] = y_sample[:32]
    ym = ydf.GradientBoostedTreesLearner(
        label="y",
        task=ydf.Task.REGRESSION,
        num_trees=1,
        max_depth=6,
        shrinkage=1.0,
    ).train(ds_tr)
    ym.remove_tree(0)
    ym.set_initial_predictions([0.0])
    name_to_idx = {col.name: idx for idx, col in enumerate(ym.data_spec().columns)}

    def lgb_le_to_ydf_ge_f32(thr_f64: float) -> float:
        # LightGBM routes left iff `f64(x) <= thr_f64`; YDF NumericalHigherThanCondition routes
        # right iff `f32(x) >= threshold_f32`. Map to the smallest f32 strictly greater than thr_f64
        # so zero boundary rows flip across f32 inputs.
        t32 = np.float32(thr_f64)
        if float(t32) <= thr_f64:
            return float(np.nextafter(t32, np.float32(np.inf)))
        return float(t32)

    def build_node(n: dict[str, Any]) -> Any:
        if "leaf_value" in n:
            return Leaf(
                value=RegressionValue(
                    value=float(n["leaf_value"]),
                    num_examples=int(n.get("leaf_count", 1)),
                )
            )
        cond = NumericalHigherThanCondition(
            missing=not bool(n.get("default_left", True)),
            score=0.0,
            attribute=name_to_idx[f"f{n['split_feature']}"],
            threshold=lgb_le_to_ydf_ge_f32(float(n["threshold"])),
        )
        return NonLeaf(
            condition=cond,
            neg_child=build_node(n["left_child"]),
            pos_child=build_node(n["right_child"]),
        )

    dump = lgb_model.dump_model()
    for ti in dump["tree_info"]:
        ym.add_tree(Tree(root=build_node(ti["tree_structure"])))
    return ym


def _build_ydf_from_xgb(xgb_json_path: Path, x_sample: np.ndarray, y_sample: np.ndarray, n_cols: int) -> Any:
    import ydf
    from ydf.model.tree import Leaf, NonLeaf, NumericalHigherThanCondition, RegressionValue, Tree

    with open(xgb_json_path, "r", encoding="utf-8") as fh:
        xj = json.load(fh)
    base_raw = xj["learner"]["learner_model_param"]["base_score"]
    base_score = float(base_raw.strip("[]")) if isinstance(base_raw, str) else float(base_raw)

    ds_tr = {f"f{i}": x_sample[:32, i] for i in range(n_cols)}
    ds_tr["y"] = y_sample[:32]
    ym = ydf.GradientBoostedTreesLearner(
        label="y",
        task=ydf.Task.REGRESSION,
        num_trees=1,
        max_depth=6,
        shrinkage=1.0,
    ).train(ds_tr)
    ym.remove_tree(0)
    ym.set_initial_predictions([base_score])
    name_to_idx = {col.name: idx for idx, col in enumerate(ym.data_spec().columns)}

    def build_node(tree_obj: dict[str, Any], nid: int) -> Any:
        left = tree_obj["left_children"][nid]
        right = tree_obj["right_children"][nid]
        if left == -1 and right == -1:
            return Leaf(
                value=RegressionValue(
                    value=float(tree_obj["base_weights"][nid]),
                    num_examples=1,
                )
            )
        cond = NumericalHigherThanCondition(
            missing=not bool(tree_obj["default_left"][nid]),
            score=0.0,
            attribute=name_to_idx[f"f{tree_obj['split_indices'][nid]}"],
            threshold=float(tree_obj["split_conditions"][nid]),
        )
        return NonLeaf(
            condition=cond,
            neg_child=build_node(tree_obj, left),
            pos_child=build_node(tree_obj, right),
        )

    for t in xj["learner"]["gradient_booster"]["model"]["trees"]:
        ym.add_tree(Tree(root=build_node(t, 0)))
    return ym


def _make_ydf_vds(ym: Any, x: np.ndarray) -> Any:
    import ydf

    n_cols = x.shape[1]
    ds = {f"f{i}": np.ascontiguousarray(x[:, i], dtype=np.float32) for i in range(n_cols)}
    return ydf.create_vertical_dataset(
        ds,
        data_spec=ym.data_spec(),
        required_columns=ym.input_feature_names(),
    )


# ============================================================================
# Suite 1: 4-Regime Inference on Identical LightGBM & XGBoost Trees
# ============================================================================


def _run_inference_suite(req: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    import catboost as cb
    import lightgbm as lgb
    import xgboost as xgb

    cfg = req["inference"]
    n_train = int(cfg["n_train"])
    n_large = int(cfg["n_large"])
    n_cols = int(cfg["n_cols"])
    n_trees = int(cfg["n_trees"])
    max_depth = int(cfg["max_depth"])
    num_leaves = int(cfg["num_leaves"])
    n_online_queries = int(cfg["n_online_queries"])
    micro_batches = [int(b) for b in cfg["micro_batches"]]
    threads_nt = int(req["threads_nt"])
    warmups = int(req["warmups"])
    repeats = int(req["repeats"])
    seed = int(req["seed"])

    x_train = _load_f32(cfg["x_train_f32"], (n_train, n_cols))
    y_train = _load_f32(cfg["y_train_f32"], (n_train,))
    x_large = _load_f32(cfg["x_large_f32"], (n_large, n_cols))

    # Pre-slice 1,024 distinct contiguous single rows to avoid branch-predictor trivialization.
    pool_size = min(1024, n_large)
    x_single_pool = [np.ascontiguousarray(x_large[i : i + 1]) for i in range(pool_size)]
    x_micro = {b: np.ascontiguousarray(x_large[:b]) for b in micro_batches}
    online_warmup = min(500, max(50, n_online_queries // 20))
    micro_repeats = max(repeats * 5, 15)
    micro_warmups = max(warmups * 2, 3)

    # 1. Train canonical LightGBM `.txt` and XGBoost `.json` ensembles + matched CatBoost.
    lgb_model = lgb.train(
        {
            "objective": "regression",
            "num_leaves": num_leaves,
            "max_depth": max_depth,
            "learning_rate": 0.1,
            "lambda_l2": 1.0,
            "min_data_in_leaf": 20,
            "deterministic": True,
            "seed": seed,
            "num_threads": threads_nt,
            "verbose": -1,
        },
        lgb.Dataset(x_train, label=y_train, free_raw_data=False),
        num_boost_round=n_trees,
    )
    lgb_model_path = work_dir / "infer_lgb_model.txt"
    lgb_model.save_model(str(lgb_model_path))
    lgb_reloaded = lgb.Booster(model_file=str(lgb_model_path))

    xgb_model = xgb.train(
        {
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "grow_policy": "lossguide",
            "max_leaves": num_leaves,
            "max_depth": max_depth,
            "eta": 0.1,
            "reg_lambda": 1.0,
            "seed": seed,
            "nthread": threads_nt,
            "verbosity": 0,
        },
        xgb.DMatrix(x_train, label=y_train, nthread=threads_nt),
        num_boost_round=n_trees,
    )
    xgb_model_path = work_dir / "infer_xgb_model.json"
    xgb_model.save_model(str(xgb_model_path))
    xgb_1t = xgb.Booster()
    xgb_1t.load_model(str(xgb_model_path))
    xgb_1t.set_param({"nthread": 1})
    xgb_nt = xgb.Booster()
    xgb_nt.load_model(str(xgb_model_path))
    xgb_nt.set_param({"nthread": threads_nt})

    cb_model = cb.CatBoost(
        {
            "loss_function": "RMSE",
            "iterations": n_trees,
            "depth": max_depth,
            "learning_rate": 0.1,
            "l2_leaf_reg": 1.0,
            "border_count": 254,
            "random_seed": seed,
            "thread_count": threads_nt,
            "verbose": False,
            "allow_writing_files": False,
        }
    )
    cb_model.fit(x_train, y_train)

    online_entries: list[dict[str, Any]] = []
    micro_entries: list[dict[str, Any]] = []
    large_entries: list[dict[str, Any]] = []
    unavailable_notes: list[str] = []

    def record_engine(
        source: str,
        engine: str,
        fn_online_at: Callable[[int], Any],
        fn_micro: Callable[[int], Any],
        fn_large_1t: Callable[[], np.ndarray],
        fn_large_nt: Callable[[], np.ndarray],
        ref_preds: np.ndarray | None,
        note: str = "",
        save_pred_name: str | None = None,
    ) -> np.ndarray:
        stats = _time_online_us(online_warmup, n_online_queries, fn_online_at)
        online_entries.append(
            {
                "source": source,
                "engine": engine,
                "n_queries": n_online_queries,
                "p50_us": stats["p50_us"],
                "p95_us": stats["p95_us"],
                "p99_us": stats["p99_us"],
                "mean_us": stats["mean_us"],
                "note": note,
            }
        )

        for b in micro_batches:
            med_ms, _ = _time_median_ms(micro_warmups, micro_repeats, lambda bb=b: fn_micro(bb))
            med_us = med_ms * 1_000.0
            mrows_s = (b / (med_ms * 1e-3)) / 1e6 if med_ms > 0.0 else 0.0
            micro_entries.append(
                {
                    "source": source,
                    "engine": engine,
                    "batch_size": b,
                    "latency_us": med_us,
                    "mrows_per_s": mrows_s,
                    "note": note,
                }
            )

        t1_ms, p1 = _time_median_ms(warmups, repeats, fn_large_1t)
        tnt_ms, pnt = _time_median_ms(warmups, repeats, fn_large_nt)
        p1_arr = np.asarray(p1, dtype=np.float64).reshape(-1)
        pnt_arr = np.asarray(pnt, dtype=np.float64).reshape(-1)
        max_diff = (
            float(np.max(np.abs(p1_arr - ref_preds)))
            if ref_preds is not None
            else 0.0
        )
        # Also sanity check 1T vs NT consistency inside the engine
        max_diff_nt = float(np.max(np.abs(pnt_arr - ref_preds))) if ref_preds is not None else 0.0
        max_diff = max(max_diff, max_diff_nt)

        pred_path = None
        if save_pred_name is not None:
            pred_path = _save_f64(work_dir / save_pred_name, p1_arr)

        large_entries.append(
            {
                "source": source,
                "engine": engine,
                "n_rows": n_large,
                "time_1t_ms": t1_ms,
                "mrows_1t": (n_large / (t1_ms * 1e-3)) / 1e6 if t1_ms > 0.0 else 0.0,
                "time_nt_ms": tnt_ms,
                "mrows_nt": (n_large / (tnt_ms * 1e-3)) / 1e6 if tnt_ms > 0.0 else 0.0,
                "max_abs_diff": max_diff,
                "pred_path": pred_path,
                "note": note,
            }
        )
        return p1_arr

    # --- Source A: IDENTICAL LightGBM `.txt` trees ---
    lgb_ref = record_engine(
        source="lightgbm",
        engine="lightgbm",
        fn_online_at=lambda i: lgb_reloaded.predict(x_single_pool[i % pool_size], num_threads=1),
        fn_micro=lambda b: lgb_reloaded.predict(x_micro[b], num_threads=1),
        fn_large_1t=lambda: lgb_reloaded.predict(x_large, num_threads=1),
        fn_large_nt=lambda: lgb_reloaded.predict(x_large, num_threads=threads_nt),
        ref_preds=None,
        note="reference .txt",
        save_pred_name="infer_lgb_ref.f64",
    )

    # ONNX Runtime on exact LightGBM `.txt`
    try:
        import onnxruntime as ort
        import onnxmltools
        from onnxmltools.convert.common.data_types import FloatTensorType

        onx_lgb = onnxmltools.convert_lightgbm(
            lgb_reloaded,
            initial_types=[("input", FloatTensorType([None, n_cols]))],
        )
        onx_lgb_path = work_dir / "infer_lgb.onnx"
        onnxmltools.utils.save_model(onx_lgb, str(onx_lgb_path))

        so1 = ort.SessionOptions()
        so1.intra_op_num_threads = 1
        so1.inter_op_num_threads = 1
        sess_1t = ort.InferenceSession(str(onx_lgb_path), sess_options=so1, providers=["CPUExecutionProvider"])

        sont = ort.SessionOptions()
        sont.intra_op_num_threads = threads_nt
        sont.inter_op_num_threads = 1
        sess_nt = ort.InferenceSession(str(onx_lgb_path), sess_options=sont, providers=["CPUExecutionProvider"])
        iname = sess_1t.get_inputs()[0].name

        record_engine(
            source="lightgbm",
            engine="onnxruntime",
            fn_online_at=lambda i: sess_1t.run(None, {iname: x_single_pool[i % pool_size]})[0],
            fn_micro=lambda b: sess_1t.run(None, {iname: x_micro[b]})[0],
            fn_large_1t=lambda: sess_1t.run(None, {iname: x_large})[0],
            fn_large_nt=lambda: sess_nt.run(None, {iname: x_large})[0],
            ref_preds=lgb_ref,
            note="f32 ONNX TreeEnsemble",
        )
    except Exception as exc:
        unavailable_notes.append(f"onnxruntime(lgb): {type(exc).__name__}: {exc}")

    # lleaves (LLVM JIT) on exact LightGBM `.txt`
    try:
        import lleaves

        ll_model = lleaves.Model(model_file=str(lgb_model_path))
        ll_model.compile()
        record_engine(
            source="lightgbm",
            engine="lleaves",
            fn_online_at=lambda i: ll_model.predict(x_single_pool[i % pool_size], n_jobs=1),
            fn_micro=lambda b: ll_model.predict(x_micro[b], n_jobs=1),
            fn_large_1t=lambda: ll_model.predict(x_large, n_jobs=1),
            fn_large_nt=lambda: ll_model.predict(x_large, n_jobs=threads_nt),
            ref_preds=lgb_ref,
            note="LLVM JIT f64",
        )
    except Exception as exc:
        unavailable_notes.append(f"lleaves(lgb): {type(exc).__name__}: {exc}")

    # Treelite `tl2cgen` (GCC C codegen) & `treelite.gtil` on exact LightGBM `.txt`
    try:
        import treelite

        tl_lgb = treelite.frontend.load_lightgbm_model(str(lgb_model_path))
        record_engine(
            source="lightgbm",
            engine="treelite-gtil",
            fn_online_at=lambda i: treelite.gtil.predict(tl_lgb, x_single_pool[i % pool_size], nthread=1),
            fn_micro=lambda b: treelite.gtil.predict(tl_lgb, x_micro[b], nthread=1),
            fn_large_1t=lambda: treelite.gtil.predict(tl_lgb, x_large, nthread=1),
            fn_large_nt=lambda: treelite.gtil.predict(tl_lgb, x_large, nthread=threads_nt),
            ref_preds=lgb_ref,
            note="Treelite GTIL C++",
        )

        try:
            import tl2cgen

            so_path = work_dir / "infer_lgb_tl2cgen.so"
            tl2cgen.export_lib(
                tl_lgb,
                toolchain="gcc",
                libpath=str(so_path),
                params={"parallel_comp": min(threads_nt, 8)},
            )
            tl_p1 = tl2cgen.Predictor(str(so_path), nthread=1)
            tl_pnt = tl2cgen.Predictor(str(so_path), nthread=threads_nt)
            dm_single = [tl2cgen.DMatrix(r) for r in x_single_pool]
            dm_micro = {b: tl2cgen.DMatrix(x_micro[b]) for b in micro_batches}
            dm_large = tl2cgen.DMatrix(x_large)
            record_engine(
                source="lightgbm",
                engine="treelite-tl2cgen",
                fn_online_at=lambda i: tl_p1.predict(dm_single[i % pool_size]),
                fn_micro=lambda b: tl_p1.predict(dm_micro[b]),
                fn_large_1t=lambda: tl_p1.predict(dm_large),
                fn_large_nt=lambda: tl_pnt.predict(dm_large),
                ref_preds=lgb_ref,
                note="GCC C codegen (pre-DMatrix)",
            )
        except Exception as exc:
            unavailable_notes.append(f"tl2cgen(lgb): {type(exc).__name__}: {exc}")
    except Exception as exc:
        unavailable_notes.append(f"treelite(lgb): {type(exc).__name__}: {exc}")

    # YDF QuickScorer on exact LightGBM `.txt`
    try:
        ym_lgb = _build_ydf_from_lgb(lgb_reloaded, x_train, y_train, n_cols)
        ydf_engine = ym_lgb.list_compatible_engines()[0]
        vds_single = [_make_ydf_vds(ym_lgb, r) for r in x_single_pool]
        vds_micro = {b: _make_ydf_vds(ym_lgb, x_micro[b]) for b in micro_batches}
        vds_large = _make_ydf_vds(ym_lgb, x_large)
        record_engine(
            source="lightgbm",
            engine="ydf-quickscorer",
            fn_online_at=lambda i: ym_lgb.predict(vds_single[i % pool_size], num_threads=1),
            fn_micro=lambda b: ym_lgb.predict(vds_micro[b], num_threads=1),
            fn_large_1t=lambda: ym_lgb.predict(vds_large, num_threads=1),
            fn_large_nt=lambda: ym_lgb.predict(vds_large, num_threads=threads_nt),
            ref_preds=lgb_ref,
            note=f"{ydf_engine} (pre-VDS)",
        )
    except Exception as exc:
        unavailable_notes.append(f"ydf(lgb): {type(exc).__name__}: {exc}")

    # CatBoost (matched depth-6 oblivious model on identical training data)
    record_engine(
        source="lightgbm",
        engine="catboost",
        fn_online_at=lambda i: cb_model.predict(x_single_pool[i % pool_size], thread_count=1),
        fn_micro=lambda b: cb_model.predict(x_micro[b], thread_count=1),
        fn_large_1t=lambda: cb_model.predict(x_large, thread_count=1),
        fn_large_nt=lambda: cb_model.predict(x_large, thread_count=threads_nt),
        ref_preds=None,
        note="matched depth-6 oblivious (own trees)",
    )

    # --- Source B: IDENTICAL XGBoost `.json` trees ---
    xgb_ref = record_engine(
        source="xgboost",
        engine="xgboost-inplace",
        fn_online_at=lambda i: xgb_1t.inplace_predict(x_single_pool[i % pool_size]),
        fn_micro=lambda b: xgb_1t.inplace_predict(x_micro[b]),
        fn_large_1t=lambda: xgb_1t.inplace_predict(x_large),
        fn_large_nt=lambda: xgb_nt.inplace_predict(x_large),
        ref_preds=None,
        note="reference .json",
        save_pred_name="infer_xgb_ref.f64",
    )

    # ONNX Runtime on exact XGBoost `.json`
    try:
        import onnxruntime as ort
        import onnxmltools
        from onnxmltools.convert.common.data_types import FloatTensorType

        onx_xgb = onnxmltools.convert_xgboost(
            xgb_1t,
            initial_types=[("input", FloatTensorType([None, n_cols]))],
        )
        onx_xgb_path = work_dir / "infer_xgb.onnx"
        onnxmltools.utils.save_model(onx_xgb, str(onx_xgb_path))

        so1 = ort.SessionOptions()
        so1.intra_op_num_threads = 1
        so1.inter_op_num_threads = 1
        sess_x1 = ort.InferenceSession(str(onx_xgb_path), sess_options=so1, providers=["CPUExecutionProvider"])

        sont = ort.SessionOptions()
        sont.intra_op_num_threads = threads_nt
        sont.inter_op_num_threads = 1
        sess_xnt = ort.InferenceSession(str(onx_xgb_path), sess_options=sont, providers=["CPUExecutionProvider"])
        iname_x = sess_x1.get_inputs()[0].name

        record_engine(
            source="xgboost",
            engine="onnxruntime",
            fn_online_at=lambda i: sess_x1.run(None, {iname_x: x_single_pool[i % pool_size]})[0],
            fn_micro=lambda b: sess_x1.run(None, {iname_x: x_micro[b]})[0],
            fn_large_1t=lambda: sess_x1.run(None, {iname_x: x_large})[0],
            fn_large_nt=lambda: sess_xnt.run(None, {iname_x: x_large})[0],
            ref_preds=xgb_ref,
            note="f32 ONNX TreeEnsemble",
        )
    except Exception as exc:
        unavailable_notes.append(f"onnxruntime(xgb): {type(exc).__name__}: {exc}")

    # Treelite `gtil` + `tl2cgen` on exact XGBoost `.json`
    try:
        import treelite

        tl_xgb = treelite.frontend.load_xgboost_model(str(xgb_model_path))
        record_engine(
            source="xgboost",
            engine="treelite-gtil",
            fn_online_at=lambda i: treelite.gtil.predict(tl_xgb, x_single_pool[i % pool_size], nthread=1),
            fn_micro=lambda b: treelite.gtil.predict(tl_xgb, x_micro[b], nthread=1),
            fn_large_1t=lambda: treelite.gtil.predict(tl_xgb, x_large, nthread=1),
            fn_large_nt=lambda: treelite.gtil.predict(tl_xgb, x_large, nthread=threads_nt),
            ref_preds=xgb_ref,
            note="Treelite GTIL C++",
        )

        try:
            import tl2cgen

            so_x_path = work_dir / "infer_xgb_tl2cgen.so"
            tl2cgen.export_lib(
                tl_xgb,
                toolchain="gcc",
                libpath=str(so_x_path),
                params={"parallel_comp": min(threads_nt, 8)},
            )
            tl_x1 = tl2cgen.Predictor(str(so_x_path), nthread=1)
            tl_xnt = tl2cgen.Predictor(str(so_x_path), nthread=threads_nt)
            dm_xs = [tl2cgen.DMatrix(r) for r in x_single_pool]
            dm_xm = {b: tl2cgen.DMatrix(x_micro[b]) for b in micro_batches}
            dm_xl = tl2cgen.DMatrix(x_large)
            record_engine(
                source="xgboost",
                engine="treelite-tl2cgen",
                fn_online_at=lambda i: tl_x1.predict(dm_xs[i % pool_size]),
                fn_micro=lambda b: tl_x1.predict(dm_xm[b]),
                fn_large_1t=lambda: tl_x1.predict(dm_xl),
                fn_large_nt=lambda: tl_xnt.predict(dm_xl),
                ref_preds=xgb_ref,
                note="GCC C codegen (pre-DMatrix)",
            )
        except Exception as exc:
            unavailable_notes.append(f"tl2cgen(xgb): {type(exc).__name__}: {exc}")
    except Exception as exc:
        unavailable_notes.append(f"treelite(xgb): {type(exc).__name__}: {exc}")

    # YDF QuickScorer on exact XGBoost `.json`
    try:
        ym_xgb = _build_ydf_from_xgb(xgb_model_path, x_train, y_train, n_cols)
        ydf_x_engine = ym_xgb.list_compatible_engines()[0]
        vds_xs = [_make_ydf_vds(ym_xgb, r) for r in x_single_pool]
        vds_xm = {b: _make_ydf_vds(ym_xgb, x_micro[b]) for b in micro_batches}
        vds_xl = _make_ydf_vds(ym_xgb, x_large)
        record_engine(
            source="xgboost",
            engine="ydf-quickscorer",
            fn_online_at=lambda i: ym_xgb.predict(vds_xs[i % pool_size], num_threads=1),
            fn_micro=lambda b: ym_xgb.predict(vds_xm[b], num_threads=1),
            fn_large_1t=lambda: ym_xgb.predict(vds_xl, num_threads=1),
            fn_large_nt=lambda: ym_xgb.predict(vds_xl, num_threads=threads_nt),
            ref_preds=xgb_ref,
            note=f"{ydf_x_engine} (pre-VDS)",
        )
    except Exception as exc:
        unavailable_notes.append(f"ydf(xgb): {type(exc).__name__}: {exc}")

    return {
        "lgb_model_path": str(lgb_model_path),
        "xgb_model_path": str(xgb_model_path),
        "lgb_ref_pred_path": str(work_dir / "infer_lgb_ref.f64"),
        "xgb_ref_pred_path": str(work_dir / "infer_xgb_ref.f64"),
        "online": online_entries,
        "micro": micro_entries,
        "large": large_entries,
        "unavailable": unavailable_notes,
    }


# ============================================================================
# Suite 2: Real-World Public Tabular Datasets (California Housing + Covertype)
# ============================================================================


def _run_real_suite(req: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    import catboost as cb
    import lightgbm as lgb
    import shap
    import xgboost as xgb
    from sklearn.datasets import fetch_california_housing, fetch_covtype
    from sklearn.ensemble import RandomForestRegressor

    cfg = req["real"]
    data_dir = cfg.get("data_dir") or str(work_dir / "datasets")
    os.makedirs(data_dir, exist_ok=True)
    threads_nt = int(req["threads_nt"])
    warmups = int(req["warmups"])
    repeats = int(req["repeats"])
    seed = int(req["seed"])
    smoke = bool(cfg["smoke"])

    cal_trees = int(cfg["cal_n_trees"])
    cal_rf_trees = int(cfg["cal_rf_trees"])
    cal_shap_eval = int(cfg["cal_shap_eval"])
    cov_rounds = int(cfg["cov_rounds"])

    out: dict[str, Any] = {"california": None, "covtype": None, "unavailable": []}

    # --- 2a. California Housing (20,640 x 8, deterministic 80/20 split) ---
    try:
        cal = fetch_california_housing(data_home=data_dir)
        x_all = np.ascontiguousarray(cal.data, dtype=np.float32)
        y_all = np.ascontiguousarray(cal.target, dtype=np.float32)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(x_all.shape[0])
        if smoke:
            perm = perm[:2500]
        n_total = len(perm)
        n_tr = int(round(n_total * 0.8))
        tr_idx = perm[:n_tr]
        te_idx = perm[n_tr:]

        x_tr = np.ascontiguousarray(x_all[tr_idx], dtype=np.float32)
        y_tr = np.ascontiguousarray(y_all[tr_idx], dtype=np.float32)
        x_te = np.ascontiguousarray(x_all[te_idx], dtype=np.float32)
        y_te = np.ascontiguousarray(y_all[te_idx], dtype=np.float32)
        n_cols = int(x_tr.shape[1])

        x_tr_p = _save_f32(work_dir / "cal_x_tr.bin", x_tr)
        y_tr_p = _save_f32(work_dir / "cal_y_tr.bin", y_tr)
        x_te_p = _save_f32(work_dir / "cal_x_te.bin", x_te)
        y_te_p = _save_f32(work_dir / "cal_y_te.bin", y_te)

        cal_models: list[dict[str, Any]] = []
        cal_lgb_l2_model_path: str | None = None
        cal_xgb_l2_model_path: str | None = None
        cal_lgb_l2_model: Any = None
        cal_xgb_l2_model: Any = None

        def run_cal_lgb(task: str, extra: dict[str, Any], save_model: bool = False) -> None:
            nonlocal cal_lgb_l2_model_path, cal_lgb_l2_model

            def fit(nt: int) -> lgb.Booster:
                p: dict[str, Any] = {
                    "num_leaves": 31,
                    "max_depth": 6,
                    "learning_rate": 0.1,
                    "lambda_l2": 1.0,
                    "min_data_in_leaf": 20,
                    "max_bin": 255,
                    "deterministic": True,
                    "seed": seed,
                    "num_threads": nt,
                    "verbose": -1,
                }
                p.update(extra)
                return lgb.train(p, lgb.Dataset(x_tr, label=y_tr, free_raw_data=False), num_boost_round=cal_trees)

            t1, _ = _time_median_ms(warmups, repeats, lambda: fit(1))
            tnt, m = _time_median_ms(warmups, repeats, lambda: fit(threads_nt))
            p1, _ = _time_median_ms(warmups, repeats, lambda: m.predict(x_te, raw_score=True, num_threads=1))
            pnt, pred = _time_median_ms(warmups, repeats, lambda: m.predict(x_te, raw_score=True, num_threads=threads_nt))
            pp = _save_f64(work_dir / f"cal_{task}_lgb.f64", np.asarray(pred, dtype=np.float64))
            cal_models.append(
                {
                    "task": task,
                    "engine": "lightgbm",
                    "train_1t_ms": t1,
                    "train_nt_ms": tnt,
                    "predict_1t_ms": p1,
                    "predict_nt_ms": pnt,
                    "pred_path": pp,
                    "note": "",
                }
            )
            if save_model:
                mp = work_dir / "cal_l2_lgb.txt"
                m.save_model(str(mp))
                cal_lgb_l2_model_path = str(mp)
                cal_lgb_l2_model = lgb.Booster(model_file=str(mp))

        def run_cal_xgb(task: str, extra: dict[str, Any], note: str = "", save_model: bool = False) -> None:
            nonlocal cal_xgb_l2_model_path, cal_xgb_l2_model

            def fit(nt: int) -> xgb.Booster:
                p: dict[str, Any] = {
                    "tree_method": "hist",
                    "grow_policy": "lossguide",
                    "max_leaves": 31,
                    "max_depth": 6,
                    "max_bin": 255,
                    "eta": 0.1,
                    "reg_lambda": 1.0,
                    "min_child_weight": 1.0,
                    "seed": seed,
                    "nthread": nt,
                    "verbosity": 0,
                }
                p.update(extra)
                return xgb.train(p, xgb.DMatrix(x_tr, label=y_tr, nthread=nt), num_boost_round=cal_trees)

            t1, m1 = _time_median_ms(warmups, repeats, lambda: fit(1))
            tnt, mnt = _time_median_ms(warmups, repeats, lambda: fit(threads_nt))
            p1, _ = _time_median_ms(warmups, repeats, lambda: m1.inplace_predict(x_te, predict_type="margin"))
            pnt, pred = _time_median_ms(warmups, repeats, lambda: mnt.inplace_predict(x_te, predict_type="margin"))
            pp = _save_f64(work_dir / f"cal_{task}_xgb.f64", np.asarray(pred, dtype=np.float64))
            cal_models.append(
                {
                    "task": task,
                    "engine": "xgboost",
                    "train_1t_ms": t1,
                    "train_nt_ms": tnt,
                    "predict_1t_ms": p1,
                    "predict_nt_ms": pnt,
                    "pred_path": pp,
                    "note": note,
                }
            )
            if save_model:
                mp = work_dir / "cal_l2_xgb.json"
                mnt.save_model(str(mp))
                cal_xgb_l2_model_path = str(mp)
                cal_xgb_l2_model = xgb.Booster()
                cal_xgb_l2_model.load_model(str(mp))

        def run_cal_cb(task: str, loss_fn: str, note: str = "") -> None:
            def fit(nt: int) -> cb.CatBoost:
                m = cb.CatBoost(
                    {
                        "loss_function": loss_fn,
                        "iterations": cal_trees,
                        "depth": 6,
                        "learning_rate": 0.1,
                        "l2_leaf_reg": 1.0,
                        "border_count": 254,
                        "random_seed": seed,
                        "thread_count": nt,
                        "verbose": False,
                        "allow_writing_files": False,
                    }
                )
                m.fit(x_tr, y_tr)
                return m

            t1, _ = _time_median_ms(warmups, repeats, lambda: fit(1))
            tnt, m = _time_median_ms(warmups, repeats, lambda: fit(threads_nt))
            p1, _ = _time_median_ms(warmups, repeats, lambda: m.predict(x_te, prediction_type="RawFormulaVal", thread_count=1))
            pnt, pred = _time_median_ms(warmups, repeats, lambda: m.predict(x_te, prediction_type="RawFormulaVal", thread_count=threads_nt))
            pp = _save_f64(work_dir / f"cal_{task}_cb.f64", np.asarray(pred, dtype=np.float64))
            cal_models.append(
                {
                    "task": task,
                    "engine": "catboost",
                    "train_1t_ms": t1,
                    "train_nt_ms": tnt,
                    "predict_1t_ms": p1,
                    "predict_nt_ms": pnt,
                    "pred_path": pp,
                    "note": note,
                }
            )

        run_cal_lgb("cal-l2", {"objective": "regression"}, save_model=True)
        run_cal_xgb("cal-l2", {"objective": "reg:squarederror"}, save_model=True)
        run_cal_cb("cal-l2", "RMSE")

        run_cal_lgb("cal-huber", {"objective": "huber", "alpha": 1.0})
        run_cal_xgb("cal-huber", {"objective": "reg:pseudohubererror", "huber_slope": 1.0}, note="pseudo-huber")
        run_cal_cb("cal-huber", "Huber:delta=1.0")

        run_cal_lgb("cal-quantile90", {"objective": "quantile", "alpha": 0.9})
        run_cal_xgb("cal-quantile90", {"objective": "reg:quantileerror", "quantile_alpha": 0.9})
        run_cal_cb("cal-quantile90", "Quantile:alpha=0.9")

        # RandomForestRegressor vs scikit-learn
        rf_t1, _ = _time_median_ms(
            warmups,
            repeats,
            lambda: RandomForestRegressor(
                n_estimators=cal_rf_trees,
                max_depth=12,
                min_samples_leaf=2,
                max_features="sqrt",
                n_jobs=1,
                random_state=seed,
            ).fit(x_tr, y_tr),
        )
        rf_tnt, rf_m = _time_median_ms(
            warmups,
            repeats,
            lambda: RandomForestRegressor(
                n_estimators=cal_rf_trees,
                max_depth=12,
                min_samples_leaf=2,
                max_features="sqrt",
                n_jobs=threads_nt,
                random_state=seed,
            ).fit(x_tr, y_tr),
        )
        rf_m.set_params(n_jobs=1)
        rf_p1, _ = _time_median_ms(warmups, repeats, lambda: rf_m.predict(x_te))
        rf_m.set_params(n_jobs=threads_nt)
        rf_pnt, rf_pred = _time_median_ms(warmups, repeats, lambda: rf_m.predict(x_te))
        rf_pp = _save_f64(work_dir / "cal_rf_sklearn.f64", np.asarray(rf_pred, dtype=np.float64))
        cal_models.append(
            {
                "task": "cal-rf",
                "engine": "sklearn",
                "train_1t_ms": rf_t1,
                "train_nt_ms": rf_tnt,
                "predict_1t_ms": rf_p1,
                "predict_nt_ms": rf_pnt,
                "pred_path": rf_pp,
                "note": "exact CART RF",
            }
        )

        # TreeSHAP on the exact California Housing LightGBM & XGBoost L2 models
        n_ev = min(cal_shap_eval, x_te.shape[0])
        x_ev = np.ascontiguousarray(x_te[:n_ev], dtype=np.float32)

        lgb_pc_1t, lgb_pc = _time_median_ms(
            warmups, repeats, lambda: cal_lgb_l2_model.predict(x_ev, pred_contrib=True, num_threads=1)
        )
        lgb_pc_nt, _ = _time_median_ms(
            warmups, repeats, lambda: cal_lgb_l2_model.predict(x_ev, pred_contrib=True, num_threads=threads_nt)
        )
        lgb_pc_path = _save_f64(work_dir / "cal_shap_lgb_pc.f64", np.asarray(lgb_pc, dtype=np.float64))

        exp_lgb = shap.TreeExplainer(cal_lgb_l2_model, feature_perturbation="tree_path_dependent")
        shap_lgb_1t, shap_lgb_vals = _time_median_ms(warmups, repeats, lambda: exp_lgb.shap_values(x_ev))
        shap_lgb_bias = float(np.asarray(exp_lgb.expected_value).reshape(-1)[0])
        shap_lgb_full = np.concatenate(
            [np.asarray(shap_lgb_vals, dtype=np.float64), np.full((n_ev, 1), shap_lgb_bias, dtype=np.float64)],
            axis=1,
        )
        shap_lgb_path = _save_f64(work_dir / "cal_shap_lgb_shap.f64", shap_lgb_full)

        dm_ev = xgb.DMatrix(x_ev)
        cal_xgb_l2_model.set_param({"nthread": 1})
        xgb_pc_1t, xgb_pc = _time_median_ms(
            warmups, repeats, lambda: cal_xgb_l2_model.predict(dm_ev, pred_contribs=True)
        )
        cal_xgb_l2_model.set_param({"nthread": threads_nt})
        xgb_pc_nt, _ = _time_median_ms(
            warmups, repeats, lambda: cal_xgb_l2_model.predict(dm_ev, pred_contribs=True)
        )
        xgb_pc_path = _save_f64(work_dir / "cal_shap_xgb_pc.f64", np.asarray(xgb_pc, dtype=np.float64))

        exp_xgb = shap.TreeExplainer(cal_xgb_l2_model, feature_perturbation="tree_path_dependent")
        shap_xgb_1t, shap_xgb_vals = _time_median_ms(warmups, repeats, lambda: exp_xgb.shap_values(x_ev))
        shap_xgb_bias = float(np.asarray(exp_xgb.expected_value).reshape(-1)[0])
        shap_xgb_full = np.concatenate(
            [np.asarray(shap_xgb_vals, dtype=np.float64), np.full((n_ev, 1), shap_xgb_bias, dtype=np.float64)],
            axis=1,
        )
        shap_xgb_path = _save_f64(work_dir / "cal_shap_xgb_shap.f64", shap_xgb_full)

        out["california"] = {
            "n_train": int(x_tr.shape[0]),
            "n_test": int(x_te.shape[0]),
            "n_cols": n_cols,
            "n_shap_eval": n_ev,
            "x_train_f32": x_tr_p,
            "y_train_f32": y_tr_p,
            "x_test_f32": x_te_p,
            "y_test_f32": y_te_p,
            "lgb_model_path": cal_lgb_l2_model_path,
            "xgb_model_path": cal_xgb_l2_model_path,
            "models": cal_models,
            "shap": {
                "lgb_pc_path": lgb_pc_path,
                "lgb_pc_1t_ms": lgb_pc_1t,
                "lgb_pc_nt_ms": lgb_pc_nt,
                "shap_lgb_path": shap_lgb_path,
                "shap_lgb_1t_ms": shap_lgb_1t,
                "xgb_pc_path": xgb_pc_path,
                "xgb_pc_1t_ms": xgb_pc_1t,
                "xgb_pc_nt_ms": xgb_pc_nt,
                "shap_xgb_path": shap_xgb_path,
                "shap_xgb_1t_ms": shap_xgb_1t,
            },
        }
    except Exception as exc:
        out["unavailable"].append(f"california_housing: {type(exc).__name__}: {exc}")

    # --- 2b. Covertype (581,012 x 54, 7-class, deterministic 80/20 split, NT) ---
    try:
        cov = fetch_covtype(data_home=data_dir)
        x_all = np.ascontiguousarray(cov.data, dtype=np.float32)
        # Shift labels from 1..=7 to 0..=6.
        y_all = np.ascontiguousarray(cov.target - 1, dtype=np.float32)
        rng = np.random.default_rng(seed ^ 0xC07E)
        perm = rng.permutation(x_all.shape[0])
        if smoke:
            perm = perm[:10000]
        n_total = len(perm)
        n_tr = int(round(n_total * 0.8))
        tr_idx = perm[:n_tr]
        te_idx = perm[n_tr:]

        x_tr = np.ascontiguousarray(x_all[tr_idx], dtype=np.float32)
        y_tr = np.ascontiguousarray(y_all[tr_idx], dtype=np.float32)
        x_te = np.ascontiguousarray(x_all[te_idx], dtype=np.float32)
        y_te = np.ascontiguousarray(y_all[te_idx], dtype=np.float32)
        n_cols = int(x_tr.shape[1])

        x_tr_p = _save_f32(work_dir / "cov_x_tr.bin", x_tr)
        y_tr_p = _save_f32(work_dir / "cov_y_tr.bin", y_tr)
        x_te_p = _save_f32(work_dir / "cov_x_te.bin", x_te)
        y_te_p = _save_f32(work_dir / "cov_y_te.bin", y_te)

        cov_models: list[dict[str, Any]] = []
        cov_warmups = 0 if not smoke else 0
        cov_repeats = 1 if not smoke else 1

        # LightGBM MulticlassSoftmax (NT)
        def fit_cov_lgb() -> lgb.Booster:
            return lgb.train(
                {
                    "objective": "multiclass",
                    "num_class": 7,
                    "num_leaves": 31,
                    "max_depth": 6,
                    "learning_rate": 0.1,
                    "lambda_l2": 1.0,
                    "min_data_in_leaf": 20,
                    "max_bin": 255,
                    "deterministic": False,
                    "seed": seed,
                    "num_threads": threads_nt,
                    "verbose": -1,
                },
                lgb.Dataset(x_tr, label=y_tr, free_raw_data=False),
                num_boost_round=cov_rounds,
            )

        t_lgb, m_lgb = _time_median_ms(cov_warmups, cov_repeats, fit_cov_lgb)
        p_lgb_ms, pred_lgb = _time_median_ms(
            1, max(1, repeats), lambda: m_lgb.predict(x_te, raw_score=True, num_threads=threads_nt)
        )
        cov_models.append(
            {
                "engine": "lightgbm",
                "train_nt_ms": t_lgb,
                "predict_nt_ms": p_lgb_ms,
                "raw_pred_path": _save_f64(work_dir / "cov_lgb_raw.f64", np.asarray(pred_lgb, dtype=np.float64)),
                "note": "det=false (default)",
            }
        )

        # XGBoost MulticlassSoftmax (NT)
        def fit_cov_xgb() -> xgb.Booster:
            return xgb.train(
                {
                    "objective": "multi:softprob",
                    "num_class": 7,
                    "tree_method": "hist",
                    "grow_policy": "lossguide",
                    "max_leaves": 31,
                    "max_depth": 6,
                    "max_bin": 255,
                    "eta": 0.1,
                    "reg_lambda": 1.0,
                    "min_child_weight": 1.0,
                    "seed": seed,
                    "nthread": threads_nt,
                    "verbosity": 0,
                },
                xgb.DMatrix(x_tr, label=y_tr, nthread=threads_nt),
                num_boost_round=cov_rounds,
            )

        t_xgb, m_xgb = _time_median_ms(cov_warmups, cov_repeats, fit_cov_xgb)
        p_xgb_ms, pred_xgb = _time_median_ms(
            1, max(1, repeats), lambda: m_xgb.inplace_predict(x_te, predict_type="margin")
        )
        cov_models.append(
            {
                "engine": "xgboost",
                "train_nt_ms": t_xgb,
                "predict_nt_ms": p_xgb_ms,
                "raw_pred_path": _save_f64(work_dir / "cov_xgb_raw.f64", np.asarray(pred_xgb, dtype=np.float64)),
                "note": "hist lossguide",
            }
        )

        # CatBoost MulticlassSoftmax (1T & NT, symmetric depth-6)
        y_tr_i32 = y_tr.astype(np.int32)

        def fit_cov_cb(nt: int) -> cb.CatBoost:
            m = cb.CatBoost(
                {
                    "loss_function": "MultiClass",
                    "iterations": cov_rounds,
                    "depth": 6,
                    "learning_rate": 0.1,
                    "l2_leaf_reg": 1.0,
                    "border_count": 254,
                    "random_seed": seed,
                    "thread_count": nt,
                    "verbose": False,
                    "allow_writing_files": False,
                }
            )
            m.fit(x_tr, y_tr_i32)
            return m

        t_cb_1t, _ = _time_median_ms(cov_warmups, cov_repeats, lambda: fit_cov_cb(1))
        t_cb, m_cb = _time_median_ms(cov_warmups, cov_repeats, lambda: fit_cov_cb(threads_nt))
        p_cb_1t_ms, _ = _time_median_ms(
            1,
            max(1, repeats),
            lambda: m_cb.predict(x_te, prediction_type="RawFormulaVal", thread_count=1),
        )
        p_cb_ms, pred_cb = _time_median_ms(
            1,
            max(1, repeats),
            lambda: m_cb.predict(x_te, prediction_type="RawFormulaVal", thread_count=threads_nt),
        )
        cov_models.append(
            {
                "engine": "catboost",
                "train_1t_ms": t_cb_1t,
                "train_nt_ms": t_cb,
                "predict_1t_ms": p_cb_1t_ms,
                "predict_nt_ms": p_cb_ms,
                "raw_pred_path": _save_f64(work_dir / "cov_cb_raw.f64", np.asarray(pred_cb, dtype=np.float64)),
                "note": "symmetric depth-6",
            }
        )

        out["covtype"] = {
            "n_train": int(x_tr.shape[0]),
            "n_test": int(x_te.shape[0]),
            "n_cols": n_cols,
            "num_classes": 7,
            "rounds": cov_rounds,
            "x_train_f32": x_tr_p,
            "y_train_f32": y_tr_p,
            "x_test_f32": x_te_p,
            "y_test_f32": y_te_p,
            "models": cov_models,
        }
    except Exception as exc:
        out["unavailable"].append(f"covtype: {type(exc).__name__}: {exc}")

    return out


# ============================================================================
# Suite 3: Large-Scale Synthetic GBDT Scaling (Isolated Subprocess per Engine)
# ============================================================================


def _run_scale_worker(worker_req_path: Path, worker_resp_path: Path) -> None:
    req = json.loads(worker_req_path.read_text(encoding="utf-8"))
    engine = req["engine"]
    objective = req["objective"]  # "l2" or "binary"
    n_train = int(req["n_train"])
    n_test = int(req["n_test"])
    n_cols = int(req["n_cols"])
    n_trees = int(req["n_trees"])
    threads = int(req["threads"])
    seed = int(req["seed"])
    pred_out = Path(req["pred_out"])

    x_tr = _load_f32(req["x_train_f32"], (n_train, n_cols))
    y_tr = _load_f32(req["y_train_f32"], (n_train,))
    x_te = _load_f32(req["x_test_f32"], (n_test, n_cols))

    if engine == "lightgbm":
        import lightgbm as lgb

        params = {
            "objective": "regression" if objective == "l2" else "binary",
            "num_leaves": 31,
            "max_depth": 6,
            "learning_rate": 0.1,
            "lambda_l2": 1.0,
            "min_data_in_leaf": 20,
            "min_sum_hessian_in_leaf": 1.0,
            "max_bin": 255,
            "deterministic": False,
            "seed": seed,
            "num_threads": threads,
            "verbose": -1,
        }
        t0 = time.perf_counter()
        ds = lgb.Dataset(x_tr, label=y_tr, free_raw_data=False)
        model = lgb.train(params, ds, num_boost_round=n_trees)
        train_ms = (time.perf_counter() - t0) * 1_000.0

        # Warmup once, then measure prediction cleanly.
        _ = model.predict(x_te[: min(64, n_test)], raw_score=True, num_threads=threads)
        p0 = time.perf_counter()
        preds = model.predict(x_te, raw_score=True, num_threads=threads)
        pred_ms = (time.perf_counter() - p0) * 1_000.0
        _save_f64(pred_out, np.asarray(preds, dtype=np.float64))

    elif engine == "xgboost":
        import xgboost as xgb

        params = {
            "objective": "reg:squarederror" if objective == "l2" else "binary:logistic",
            "tree_method": "hist",
            "grow_policy": "lossguide",
            "max_leaves": 31,
            "max_depth": 6,
            "max_bin": 255,
            "eta": 0.1,
            "reg_lambda": 1.0,
            "min_child_weight": 1.0,
            "seed": seed,
            "nthread": threads,
            "verbosity": 0,
        }
        t0 = time.perf_counter()
        dm = xgb.DMatrix(x_tr, label=y_tr, nthread=threads)
        model = xgb.train(params, dm, num_boost_round=n_trees)
        train_ms = (time.perf_counter() - t0) * 1_000.0

        _ = model.inplace_predict(x_te[: min(64, n_test)], predict_type="margin")
        p0 = time.perf_counter()
        preds = model.inplace_predict(x_te, predict_type="margin")
        pred_ms = (time.perf_counter() - p0) * 1_000.0
        _save_f64(pred_out, np.asarray(preds, dtype=np.float64))

    elif engine == "catboost":
        import catboost as cb

        params = {
            "loss_function": "RMSE" if objective == "l2" else "Logloss",
            "iterations": n_trees,
            "depth": 6,
            "learning_rate": 0.1,
            "l2_leaf_reg": 1.0,
            "border_count": 254,
            "random_seed": seed,
            "thread_count": threads,
            "verbose": False,
            "allow_writing_files": False,
        }
        t0 = time.perf_counter()
        model = cb.CatBoost(params)
        model.fit(x_tr, y_tr)
        train_ms = (time.perf_counter() - t0) * 1_000.0

        _ = model.predict(x_te[: min(64, n_test)], prediction_type="RawFormulaVal", thread_count=threads)
        p0 = time.perf_counter()
        preds = model.predict(x_te, prediction_type="RawFormulaVal", thread_count=threads)
        pred_ms = (time.perf_counter() - p0) * 1_000.0
        _save_f64(pred_out, np.asarray(preds, dtype=np.float64))
    else:
        raise ValueError(f"Unknown scale engine: {engine}")

    resp = {
        "train_ms": train_ms,
        "predict_ms": pred_ms,
        "peak_rss_kb": _self_peak_rss_kb(),
        "pred_path": str(pred_out),
    }
    worker_resp_path.write_text(json.dumps(resp), encoding="utf-8")


def _run_scale_suite(req: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    threads_nt = int(req["threads_nt"])
    seed = int(req["seed"])
    script_path = str(Path(__file__).resolve())
    entries: list[dict[str, Any]] = []

    for wl in req["scale"]["workloads"]:
        wl_id = wl["workload_id"]
        objective = wl["objective"]
        for engine, note in [
            ("lightgbm", "det=false (default)"),
            ("xgboost", "hist lossguide"),
            ("catboost", "symmetric depth-6"),
        ]:
            per_t: dict[int, dict[str, Any]] = {}
            for nt in (1, threads_nt):
                w_req_p = work_dir / f"scale_req_{wl_id}_{engine}_{nt}t.json"
                w_resp_p = work_dir / f"scale_resp_{wl_id}_{engine}_{nt}t.json"
                pred_out = work_dir / f"scale_pred_{wl_id}_{engine}_{nt}t.f64"
                w_payload = {
                    "engine": engine,
                    "objective": objective,
                    "n_train": wl["n_train"],
                    "n_test": wl["n_test"],
                    "n_cols": wl["n_cols"],
                    "n_trees": wl["n_trees"],
                    "threads": nt,
                    "seed": seed,
                    "x_train_f32": wl["x_train_f32"],
                    "y_train_f32": wl["y_train_f32"],
                    "x_test_f32": wl["x_test_f32"],
                    "pred_out": str(pred_out),
                }
                w_req_p.write_text(json.dumps(w_payload), encoding="utf-8")
                env = os.environ.copy()
                env["OMP_NUM_THREADS"] = str(nt)
                env["OPENBLAS_NUM_THREADS"] = "1"
                env["MKL_NUM_THREADS"] = "1"
                subprocess.run(
                    [sys.executable, script_path, "--scale-worker", str(w_req_p), str(w_resp_p)],
                    check=True,
                    env=env,
                )
                per_t[nt] = json.loads(w_resp_p.read_text(encoding="utf-8"))

            r1 = per_t[1]
            rnt = per_t[threads_nt]
            entries.append(
                {
                    "workload_id": wl_id,
                    "objective": objective,
                    "engine": engine,
                    "train_1t_ms": r1["train_ms"],
                    "train_nt_ms": rnt["train_ms"],
                    "predict_1t_ms": r1["predict_ms"],
                    "predict_nt_ms": rnt["predict_ms"],
                    "peak_rss_1t_kb": r1["peak_rss_kb"],
                    "peak_rss_nt_kb": rnt["peak_rss_kb"],
                    "raw_pred_path": rnt["pred_path"],
                    "note": note,
                }
            )

    return {"entries": entries}


def main() -> int:
    if len(sys.argv) == 4 and sys.argv[1] == "--scale-worker":
        _run_scale_worker(Path(sys.argv[2]), Path(sys.argv[3]))
        return 0

    if len(sys.argv) != 3:
        sys.stderr.write(
            "usage: rival_ext_driver.py <request.json> <response.json>\n"
            "   or: rival_ext_driver.py --scale-worker <req.json> <resp.json>\n"
        )
        return 2

    req_path = Path(sys.argv[1])
    resp_path = Path(sys.argv[2])
    req = json.loads(req_path.read_text(encoding="utf-8"))
    work_dir = Path(req["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)

    resp: dict[str, Any] = {
        "versions": _detect_versions(),
        "inference": None,
        "real": None,
        "scale": None,
    }
    if req.get("inference") is not None:
        resp["inference"] = _run_inference_suite(req, work_dir)
    if req.get("real") is not None:
        resp["real"] = _run_real_suite(req, work_dir)
    if req.get("scale") is not None:
        resp["scale"] = _run_scale_suite(req, work_dir)

    resp_path.write_text(json.dumps(resp, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
