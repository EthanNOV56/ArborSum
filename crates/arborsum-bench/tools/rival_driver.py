#!/usr/bin/env python3
"""Cross-ecosystem rival driver for `arborsum-bench bench-rivals`.

Executes LightGBM, XGBoost, CatBoost, scikit-learn, and upstream `shap` on exact
IEEE-754 binary splits materialized by `arborsum-bench`, measuring pure in-process
kernel wall-clock time via `time.perf_counter()` (excluding Python startup and disk I/O)
at identical 1T and NT thread counts, and exporting raw-margin predictions, fitted
models (`.txt`/`.json`), and SHAP arrays back to Rust for unified evaluation and
exact parity checking.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable

# Prevent hidden BLAS/OpenMP oversubscription in numpy/scipy helpers before import.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np


def _load_f32(path: str, shape: tuple[int, ...]) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.float32)
    return arr.reshape(shape)


def _load_f64(path: str, shape: tuple[int, ...]) -> np.ndarray:
    arr = np.fromfile(path, dtype=np.float64)
    return arr.reshape(shape)


def _load_u32(path: str) -> np.ndarray:
    return np.fromfile(path, dtype=np.uint32)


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


def _group_ids_from_sizes(groups: np.ndarray) -> np.ndarray:
    return np.repeat(np.arange(len(groups), dtype=np.int32), groups.astype(np.int64))


def _detect_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version.split()[0], "numpy": np.__version__}
    for mod_name in ("scipy", "lightgbm", "xgboost", "catboost", "sklearn", "shap"):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = getattr(mod, "__version__", "unknown")
        except Exception:
            versions[mod_name] = "unavailable"
    return versions


# ============================================================================
# Suite 1: GBDT (LightGBM, XGBoost, CatBoost) + Exported Models for Interop
# ============================================================================


def _run_gbdt_suite(req: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    import catboost as cb
    import lightgbm as lgb
    import xgboost as xgb

    cfg = req["gbdt"]
    n_train = int(cfg["n_train"])
    n_test = int(cfg["n_test"])
    n_cols = int(cfg["n_cols"])
    n_est = int(cfg["n_estimators"])
    n_est_mc = int(cfg["n_estimators_multiclass"])
    max_depth = int(cfg["max_depth"])
    num_leaves = int(cfg["num_leaves"])
    lr = float(cfg["learning_rate"])
    reg_lambda = float(cfg["reg_lambda"])
    max_bin = int(cfg["max_bin"])
    threads_nt = int(req["threads_nt"])
    warmups = int(req["warmups"])
    repeats = int(req["repeats"])
    seed = int(req["seed"])

    x_train = _load_f32(cfg["x_train_f32"], (n_train, n_cols))
    x_test = _load_f32(cfg["x_test_f32"], (n_test, n_cols))
    y_reg_tr = _load_f32(cfg["y_reg_train"], (n_train,))
    y_bin_tr = _load_f32(cfg["y_bin_train"], (n_train,))
    y_mc_tr = _load_f32(cfg["y_mc_train"], (n_train,))
    y_pos_tr = _load_f32(cfg["y_pos_train"], (n_train,))
    y_rank_tr = _load_f32(cfg["y_rank_train"], (n_train,))
    y_multi_tr = (
        _load_f32(cfg["y_multi_train"], (n_train, 3))
        if cfg.get("y_multi_train")
        else None
    )
    rank_groups_tr = _load_u32(cfg["rank_groups_train"])
    rank_gid_tr = _group_ids_from_sizes(rank_groups_tr)

    results: list[dict[str, Any]] = []
    exported_models: list[dict[str, Any]] = []

    def record(
        task: str,
        engine: str,
        train_1t_ms: float,
        train_nt_ms: float,
        pred_1t_ms: float,
        pred_nt_ms: float,
        raw_preds: np.ndarray,
        note: str = "",
    ) -> None:
        pred_path = work_dir / f"gbdt_{task}_{engine}_raw.f64"
        _save_f64(pred_path, raw_preds.reshape(-1))
        results.append(
            {
                "task": task,
                "engine": engine,
                "train_1t_ms": train_1t_ms,
                "train_nt_ms": train_nt_ms,
                "predict_1t_ms": pred_1t_ms,
                "predict_nt_ms": pred_nt_ms,
                "raw_pred_path": str(pred_path),
                "note": note,
            }
        )

    def run_lgb_case(
        task: str,
        params_extra: dict[str, Any],
        y_tr: np.ndarray,
        rounds: int,
        groups: np.ndarray | None = None,
        export_interop: bool = False,
        predict_raw_score: bool = True,
    ) -> None:
        def make_params(n_threads: int) -> dict[str, Any]:
            p: dict[str, Any] = {
                "learning_rate": lr,
                "num_leaves": num_leaves,
                "max_depth": max_depth,
                "max_bin": max_bin,
                "lambda_l2": reg_lambda,
                "min_data_in_leaf": 20,
                "min_sum_hessian_in_leaf": 1.0,
                "deterministic": True,
                "seed": seed,
                "num_threads": n_threads,
                "verbose": -1,
            }
            p.update(params_extra)
            return p

        def fit_once(n_threads: int) -> lgb.Booster:
            ds = lgb.Dataset(x_train, label=y_tr, group=groups, free_raw_data=False)
            return lgb.train(make_params(n_threads), ds, num_boost_round=rounds)

        t1_ms, _ = _time_median_ms(warmups, repeats, lambda: fit_once(1))
        tnt_ms, model = _time_median_ms(warmups, repeats, lambda: fit_once(threads_nt))
        p1_ms, raw_1t = _time_median_ms(
            warmups,
            repeats,
            lambda: model.predict(x_test, raw_score=predict_raw_score, num_threads=1),
        )
        pnt_ms, raw_nt = _time_median_ms(
            warmups,
            repeats,
            lambda: model.predict(x_test, raw_score=predict_raw_score, num_threads=threads_nt),
        )
        record(task, "lightgbm", t1_ms, tnt_ms, p1_ms, pnt_ms, np.asarray(raw_nt, dtype=np.float64))

        if export_interop:
            model_path = work_dir / f"interop_lgb_{task}.txt"
            model.save_model(str(model_path))
            post_1t_ms, post_preds = _time_median_ms(
                warmups, repeats, lambda: model.predict(x_test, raw_score=False, num_threads=1)
            )
            post_nt_ms, _ = _time_median_ms(
                warmups,
                repeats,
                lambda: model.predict(x_test, raw_score=False, num_threads=threads_nt),
            )
            post_path = work_dir / f"interop_lgb_{task}_post.f64"
            raw_path = work_dir / f"interop_lgb_{task}_raw.f64"
            _save_f64(post_path, np.asarray(post_preds, dtype=np.float64).reshape(-1))
            _save_f64(raw_path, np.asarray(raw_1t, dtype=np.float64).reshape(-1))
            exported_models.append(
                {
                    "task": task,
                    "source": "lightgbm",
                    "model_path": str(model_path),
                    "raw_pred_path": str(raw_path),
                    "post_pred_path": str(post_path),
                    "rival_predict_1t_ms": post_1t_ms,
                    "rival_predict_nt_ms": post_nt_ms,
                }
            )

    def run_xgb_case(
        task: str,
        params_extra: dict[str, Any],
        y_tr: np.ndarray,
        rounds: int,
        groups: np.ndarray | None = None,
        export_interop: bool = False,
        note: str = "",
    ) -> None:
        def make_params(n_threads: int) -> dict[str, Any]:
            p: dict[str, Any] = {
                "tree_method": "hist",
                "grow_policy": "lossguide",
                "max_leaves": num_leaves,
                "max_depth": max_depth,
                "max_bin": max_bin,
                "eta": lr,
                "reg_lambda": reg_lambda,
                "min_child_weight": 1.0,
                "seed": seed,
                "nthread": n_threads,
                "verbosity": 0,
            }
            p.update(params_extra)
            return p

        def fit_once(n_threads: int) -> xgb.Booster:
            dm_tr = xgb.DMatrix(x_train, label=y_tr, nthread=n_threads)
            if groups is not None:
                dm_tr.set_group(groups)
            return xgb.train(make_params(n_threads), dm_tr, num_boost_round=rounds)

        t1_ms, model_1t = _time_median_ms(warmups, repeats, lambda: fit_once(1))
        tnt_ms, model_nt = _time_median_ms(warmups, repeats, lambda: fit_once(threads_nt))

        p1_ms, _ = _time_median_ms(
            warmups, repeats, lambda: model_1t.inplace_predict(x_test, predict_type="margin")
        )
        pnt_ms, raw_nt = _time_median_ms(
            warmups, repeats, lambda: model_nt.inplace_predict(x_test, predict_type="margin")
        )
        record(
            task,
            "xgboost",
            t1_ms,
            tnt_ms,
            p1_ms,
            pnt_ms,
            np.asarray(raw_nt, dtype=np.float64),
            note=note,
        )

        if export_interop:
            model_path = work_dir / f"interop_xgb_{task}.json"
            model_nt.save_model(str(model_path))
            post_1t_ms, _ = _time_median_ms(
                warmups, repeats, lambda: model_1t.inplace_predict(x_test, predict_type="value")
            )
            post_nt_ms, post_preds = _time_median_ms(
                warmups, repeats, lambda: model_nt.inplace_predict(x_test, predict_type="value")
            )
            post_path = work_dir / f"interop_xgb_{task}_post.f64"
            raw_path = work_dir / f"interop_xgb_{task}_raw.f64"
            _save_f64(post_path, np.asarray(post_preds, dtype=np.float64).reshape(-1))
            _save_f64(raw_path, np.asarray(raw_nt, dtype=np.float64).reshape(-1))
            exported_models.append(
                {
                    "task": task,
                    "source": "xgboost",
                    "model_path": str(model_path),
                    "raw_pred_path": str(raw_path),
                    "post_pred_path": str(post_path),
                    "rival_predict_1t_ms": post_1t_ms,
                    "rival_predict_nt_ms": post_nt_ms,
                }
            )

    def run_cb_case(
        task: str,
        loss_fn: str,
        y_tr: np.ndarray,
        rounds: int,
        gid: np.ndarray | None = None,
        note: str = "",
    ) -> None:
        is_cls = loss_fn in ("MultiClass", "MultiClassOneVsAll")
        y_use = y_tr.astype(np.int32) if is_cls else y_tr

        def fit_once(n_threads: int) -> cb.CatBoost:
            params: dict[str, Any] = {
                "loss_function": loss_fn,
                "iterations": rounds,
                "depth": max_depth,
                "learning_rate": lr,
                "l2_leaf_reg": reg_lambda,
                "border_count": min(max_bin, 254),
                "random_seed": seed,
                "thread_count": n_threads,
                "verbose": False,
                "allow_writing_files": False,
            }
            model = cb.CatBoost(params)
            if gid is not None:
                model.fit(cb.Pool(x_train, y_use, group_id=gid))
            else:
                model.fit(x_train, y_use)
            return model

        t1_ms, _ = _time_median_ms(warmups, repeats, lambda: fit_once(1))
        tnt_ms, model = _time_median_ms(warmups, repeats, lambda: fit_once(threads_nt))
        p1_ms, _ = _time_median_ms(
            warmups,
            repeats,
            lambda: model.predict(x_test, prediction_type="RawFormulaVal", thread_count=1),
        )
        pnt_ms, raw_nt = _time_median_ms(
            warmups,
            repeats,
            lambda: model.predict(
                x_test, prediction_type="RawFormulaVal", thread_count=threads_nt
            ),
        )
        record(
            task,
            "catboost",
            t1_ms,
            tnt_ms,
            p1_ms,
            pnt_ms,
            np.asarray(raw_nt, dtype=np.float64),
            note=note,
        )

    # 1. L2
    run_lgb_case("l2", {"objective": "regression"}, y_reg_tr, n_est, export_interop=True)
    run_xgb_case("l2", {"objective": "reg:squarederror"}, y_reg_tr, n_est, export_interop=True)
    run_cb_case("l2", "RMSE", y_reg_tr, n_est)

    # 2. BinaryLogLoss
    run_lgb_case("binary", {"objective": "binary"}, y_bin_tr, n_est, export_interop=True)
    run_xgb_case("binary", {"objective": "binary:logistic"}, y_bin_tr, n_est, export_interop=True)
    run_cb_case("binary", "Logloss", y_bin_tr, n_est)

    # 3. MulticlassSoftmax (K = 4)
    run_lgb_case(
        "multiclass-softmax",
        {"objective": "multiclass", "num_class": 4},
        y_mc_tr,
        n_est_mc,
        export_interop=True,
    )
    run_xgb_case(
        "multiclass-softmax",
        {"objective": "multi:softprob", "num_class": 4},
        y_mc_tr,
        n_est_mc,
        export_interop=True,
    )
    run_cb_case("multiclass-softmax", "MultiClass", y_mc_tr, n_est_mc)

    # 4. MulticlassOva (K = 4)
    run_lgb_case(
        "multiclass-ova",
        {"objective": "multiclassova", "num_class": 4},
        y_mc_tr,
        n_est_mc,
        export_interop=True,
    )
    run_cb_case("multiclass-ova", "MultiClassOneVsAll", y_mc_tr, n_est_mc)

    # 5. Huber (delta = 1.0)
    run_lgb_case("huber", {"objective": "huber", "alpha": 1.0}, y_reg_tr, n_est)
    run_xgb_case(
        "huber",
        {"objective": "reg:pseudohubererror", "huber_slope": 1.0},
        y_reg_tr,
        n_est,
        note="pseudo-huber",
    )
    run_cb_case("huber", "Huber:delta=1.0", y_reg_tr, n_est)

    # 6. Quantile (alpha = 0.7)
    run_lgb_case("quantile", {"objective": "quantile", "alpha": 0.7}, y_reg_tr, n_est)
    run_xgb_case(
        "quantile", {"objective": "reg:quantileerror", "quantile_alpha": 0.7}, y_reg_tr, n_est
    )
    run_cb_case("quantile", "Quantile:alpha=0.7", y_reg_tr, n_est)

    # 7. Mape
    run_lgb_case("mape", {"objective": "mape"}, y_pos_tr, n_est)
    run_cb_case("mape", "MAPE", y_pos_tr, n_est)

    # 8. Poisson
    run_lgb_case("poisson", {"objective": "poisson"}, y_pos_tr, n_est, export_interop=True)
    run_xgb_case("poisson", {"objective": "count:poisson"}, y_pos_tr, n_est)
    run_cb_case("poisson", "Poisson", y_pos_tr, n_est)

    # 9. Tweedie (rho = 1.5)
    run_lgb_case(
        "tweedie", {"objective": "tweedie", "tweedie_variance_power": 1.5}, y_pos_tr, n_est
    )
    run_xgb_case(
        "tweedie", {"objective": "reg:tweedie", "tweedie_variance_power": 1.5}, y_pos_tr, n_est
    )
    run_cb_case("tweedie", "Tweedie:variance_power=1.5", y_pos_tr, n_est)

    # 10. LambdaRank (NDCG@10)
    run_lgb_case(
        "lambdarank",
        {"objective": "lambdarank", "ndcg_eval_at": [10]},
        y_rank_tr,
        n_est,
        groups=rank_groups_tr,
    )
    run_xgb_case(
        "lambdarank",
        {"objective": "rank:ndcg", "eval_metric": "ndcg@10"},
        y_rank_tr,
        n_est,
        groups=rank_groups_tr,
    )
    run_cb_case("lambdarank", "YetiRank", y_rank_tr, n_est, gid=rank_gid_tr, note="YetiRank")

    # 11. XeNdcg (NDCG@10)
    run_lgb_case(
        "xendcg",
        {"objective": "rank_xendcg", "ndcg_eval_at": [10]},
        y_rank_tr,
        n_est,
        groups=rank_groups_tr,
    )

    # 12. BoostingType::Rf (`raw_score=False` applies LightGBM's `1 / n_trees` RF averaging)
    run_lgb_case(
        "rf",
        {
            "objective": "regression",
            "boosting_type": "rf",
            "learning_rate": 1.0,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
        },
        y_reg_tr,
        n_est,
        predict_raw_score=False,
    )
    run_xgb_case(
        "rf",
        {
            "objective": "reg:squarederror",
            "eta": 1.0,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "num_parallel_tree": n_est,
        },
        y_reg_tr,
        1,
        note="num_parallel_tree",
    )

    # 13. BoostingType::Dart
    run_lgb_case(
        "dart",
        {
            "objective": "regression",
            "boosting_type": "dart",
            "drop_rate": 0.1,
            "max_drop": 50,
            "skip_drop": 0.5,
        },
        y_reg_tr,
        n_est,
    )
    run_xgb_case(
        "dart",
        {
            "objective": "reg:squarederror",
            "booster": "dart",
            "rate_drop": 0.1,
            "skip_drop": 0.5,
        },
        y_reg_tr,
        n_est,
    )

    # 14. Gamma (log-link GammaDeviance vs LightGBM `gamma` & XGBoost `reg:gamma`)
    run_lgb_case("gamma", {"objective": "gamma"}, y_pos_tr, n_est)
    run_xgb_case("gamma", {"objective": "reg:gamma"}, y_pos_tr, n_est)

    # 15. MultiRMSE (K = 3 vs CatBoost `MultiRMSE` & XGBoost multi-target `reg:squarederror`)
    if y_multi_tr is not None:
        run_cb_case("multi-rmse", "MultiRMSE", y_multi_tr, n_est_mc)
        run_xgb_case(
            "multi-rmse",
            {"objective": "reg:squarederror", "multi_strategy": "multi_output_tree"},
            y_multi_tr,
            n_est_mc,
            note="multi_output_tree",
        )

    # 16. MultiQuantile (alphas = [0.1, 0.5, 0.9] vs CatBoost `MultiQuantile`)
    run_cb_case(
        "multi-quantile",
        "MultiQuantile:alpha=0.1,0.5,0.9",
        y_reg_tr,
        n_est_mc,
    )

    # 17. NormalNLL vs CatBoost `RMSEWithUncertainty`
    # CatBoost `prediction_type="RMSEWithUncertainty"` returns `(n_test, 2)` `[mean, variance]`;
    # convert `variance` to `log_sigma = 0.5 * ln(max(var, 1e-30))` so Rust `NormalNll` scores
    # both models under the identical Gaussian NLL `0.5*ln(2*pi) + log_sigma + 0.5*((y-mu)/sigma)^2`.
    def fit_cb_unc(n_threads: int) -> cb.CatBoost:
        m = cb.CatBoost(
            {
                "loss_function": "RMSEWithUncertainty",
                "iterations": n_est,
                "depth": max_depth,
                "learning_rate": lr,
                "l2_leaf_reg": reg_lambda,
                "border_count": min(max_bin, 254),
                "random_seed": seed,
                "thread_count": n_threads,
                "verbose": False,
                "allow_writing_files": False,
            }
        )
        m.fit(x_train, y_reg_tr)
        return m

    cb_u_t1, _ = _time_median_ms(warmups, repeats, lambda: fit_cb_unc(1))
    cb_u_tnt, cb_u_model = _time_median_ms(warmups, repeats, lambda: fit_cb_unc(threads_nt))
    cb_u_p1, _ = _time_median_ms(
        warmups,
        repeats,
        lambda: cb_u_model.predict(x_test, prediction_type="RMSEWithUncertainty", thread_count=1),
    )
    cb_u_pnt, cb_u_pred = _time_median_ms(
        warmups,
        repeats,
        lambda: cb_u_model.predict(
            x_test, prediction_type="RMSEWithUncertainty", thread_count=threads_nt
        ),
    )
    cb_u_arr = np.asarray(cb_u_pred, dtype=np.float64).reshape(n_test, 2)
    cb_u_mu_logsigma = np.empty((n_test, 2), dtype=np.float64)
    cb_u_mu_logsigma[:, 0] = cb_u_arr[:, 0]
    cb_u_mu_logsigma[:, 1] = 0.5 * np.log(np.maximum(cb_u_arr[:, 1], 1e-30))
    record(
        "normal-nll",
        "catboost",
        cb_u_t1,
        cb_u_tnt,
        cb_u_p1,
        cb_u_pnt,
        cb_u_mu_logsigma,
        note="RMSEWithUncertainty -> (mu, 0.5*ln(var))",
    )

    # 18. L2 Continuation (`fit_continue` vs LightGBM `init_model` & XGBoost `xgb_model`)
    r1 = max(1, n_est // 2)
    r2 = max(1, n_est - r1)
    lgb_base_params = {
        "objective": "regression",
        "learning_rate": lr,
        "num_leaves": num_leaves,
        "max_depth": max_depth,
        "max_bin": max_bin,
        "lambda_l2": reg_lambda,
        "min_data_in_leaf": 20,
        "min_sum_hessian_in_leaf": 1.0,
        "deterministic": True,
        "seed": seed,
        "verbose": -1,
    }

    def lgb_continue_once(n_threads: int) -> lgb.Booster:
        p = dict(lgb_base_params, num_threads=n_threads)
        ds = lgb.Dataset(x_train, label=y_reg_tr, free_raw_data=False)
        first = lgb.train(p, ds, num_boost_round=r1)
        return lgb.train(p, ds, num_boost_round=r2, init_model=first)

    lgb_c_t1, _ = _time_median_ms(warmups, repeats, lambda: lgb_continue_once(1))
    lgb_c_tnt, lgb_c_m = _time_median_ms(warmups, repeats, lambda: lgb_continue_once(threads_nt))
    lgb_c_p1, _ = _time_median_ms(
        warmups, repeats, lambda: lgb_c_m.predict(x_test, raw_score=True, num_threads=1)
    )
    lgb_c_pnt, lgb_c_raw = _time_median_ms(
        warmups, repeats, lambda: lgb_c_m.predict(x_test, raw_score=True, num_threads=threads_nt)
    )
    record(
        "l2-fit-continue",
        "lightgbm",
        lgb_c_t1,
        lgb_c_tnt,
        lgb_c_p1,
        lgb_c_pnt,
        np.asarray(lgb_c_raw, dtype=np.float64),
        note=f"init_model ({r1}+{r2} rounds)",
    )

    xgb_base_params = {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "grow_policy": "lossguide",
        "max_leaves": num_leaves,
        "max_depth": max_depth,
        "max_bin": max_bin,
        "eta": lr,
        "reg_lambda": reg_lambda,
        "min_child_weight": 1.0,
        "seed": seed,
        "verbosity": 0,
    }

    def xgb_continue_once(n_threads: int) -> xgb.Booster:
        p = dict(xgb_base_params, nthread=n_threads)
        dm = xgb.DMatrix(x_train, label=y_reg_tr, nthread=n_threads)
        first = xgb.train(p, dm, num_boost_round=r1)
        return xgb.train(p, dm, num_boost_round=r2, xgb_model=first)

    xgb_c_t1, xgb_c_1t = _time_median_ms(warmups, repeats, lambda: xgb_continue_once(1))
    xgb_c_tnt, xgb_c_nt = _time_median_ms(warmups, repeats, lambda: xgb_continue_once(threads_nt))
    xgb_c_p1, _ = _time_median_ms(
        warmups, repeats, lambda: xgb_c_1t.inplace_predict(x_test, predict_type="margin")
    )
    xgb_c_pnt, xgb_c_raw = _time_median_ms(
        warmups, repeats, lambda: xgb_c_nt.inplace_predict(x_test, predict_type="margin")
    )
    record(
        "l2-fit-continue",
        "xgboost",
        xgb_c_t1,
        xgb_c_tnt,
        xgb_c_p1,
        xgb_c_pnt,
        np.asarray(xgb_c_raw, dtype=np.float64),
        note=f"xgb_model ({r1}+{r2} rounds)",
    )

    return {"training": results, "exported_models": exported_models}


# ============================================================================
# Suite 2: Forest (scikit-learn CART Exact parity + RF / ET / IsolationForest)
# ============================================================================


def _run_forest_suite(req: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        ExtraTreesRegressor,
        IsolationForest,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    cfg = req["forest"]
    threads_nt = int(req["threads_nt"])
    warmups = int(req["warmups"])
    repeats = int(req["repeats"])
    seed = int(req["seed"])

    # Exact CART parity data (tie-free continuous f64, no NaNs).
    cart_n_tr = int(cfg["cart_n_train"])
    cart_n_te = int(cfg["cart_n_test"])
    cart_p = int(cfg["cart_n_cols"])
    cart_depth = int(cfg["cart_max_depth"])
    cart_min_leaf = int(cfg["cart_min_samples_leaf"])
    cx_tr = _load_f64(cfg["cart_x_train_f64"], (cart_n_tr, cart_p))
    cx_te = _load_f64(cfg["cart_x_test_f64"], (cart_n_te, cart_p))
    cy_reg = _load_f64(cfg["cart_y_reg_train_f64"], (cart_n_tr,))
    cy_cls = _load_f64(cfg["cart_y_cls_train_f64"], (cart_n_tr,)).astype(np.int32)

    cart_entries: list[dict[str, Any]] = []

    # CART Regressor squared_error
    dt_reg_t1, dt_reg = _time_median_ms(
        warmups,
        repeats,
        lambda: DecisionTreeRegressor(
            criterion="squared_error",
            max_depth=cart_depth,
            min_samples_leaf=cart_min_leaf,
            random_state=seed,
        ).fit(cx_tr, cy_reg),
    )
    dt_reg_p1, dt_reg_pred = _time_median_ms(warmups, repeats, lambda: dt_reg.predict(cx_te))
    p_path = _save_f64(work_dir / "sklearn_cart_reg.f64", dt_reg_pred)
    cart_entries.append(
        {
            "case_id": "cart-reg-exact",
            "fit_1t_ms": dt_reg_t1,
            "predict_1t_ms": dt_reg_p1,
            "pred_path": p_path,
        }
    )

    # CART Classifier Gini & LogLoss (natural-log / entropy equivalence)
    for case_id, crit in [
        ("cart-clf-exact-gini", "gini"),
        ("cart-clf-exact-entropy-ln", "log_loss"),
    ]:
        t1, dt_clf = _time_median_ms(
            warmups,
            repeats,
            lambda c=crit: DecisionTreeClassifier(
                criterion=c,
                max_depth=cart_depth,
                min_samples_leaf=cart_min_leaf,
                random_state=seed,
            ).fit(cx_tr, cy_cls),
        )
        p1, dt_proba = _time_median_ms(warmups, repeats, lambda: dt_clf.predict_proba(cx_te))
        pp = _save_f64(work_dir / f"sklearn_{case_id}.f64", dt_proba.reshape(-1))
        cart_entries.append(
            {
                "case_id": case_id,
                "fit_1t_ms": t1,
                "predict_1t_ms": p1,
                "pred_path": pp,
            }
        )

    # Ensemble Forest data (RF, ET, IsolationForest)
    n_tr = int(cfg["n_train"])
    n_te = int(cfg["n_test"])
    n_cols = int(cfg["n_cols"])
    n_trees = int(cfg["n_trees"])
    max_depth = int(cfg["max_depth"])
    min_leaf = int(cfg["min_samples_leaf"])
    x_tr = _load_f32(cfg["x_train_f32"], (n_tr, n_cols))
    x_te = _load_f32(cfg["x_test_f32"], (n_te, n_cols))
    y_reg = _load_f32(cfg["y_reg_train"], (n_tr,))
    y_cls = _load_f32(cfg["y_cls_train"], (n_tr,)).astype(np.int32)

    iso_n = int(cfg["iso_n_rows"])
    iso_p = int(cfg["iso_n_cols"])
    iso_trees = int(cfg["iso_n_trees"])
    x_iso = _load_f32(cfg["iso_x_f32"], (iso_n, iso_p))

    ens_entries: list[dict[str, Any]] = []

    def run_sk_ens(case_id: str, make_model: Callable[[int], Any], y_tr: np.ndarray | None, mode: str) -> None:
        t1_ms, _ = _time_median_ms(
            warmups,
            repeats,
            lambda: make_model(1).fit(x_iso if y_tr is None else x_tr, y_tr),
        )
        tnt_ms, model = _time_median_ms(
            warmups,
            repeats,
            lambda: make_model(threads_nt).fit(x_iso if y_tr is None else x_tr, y_tr),
        )

        def eval_fn(m: Any, n_jobs: int) -> np.ndarray:
            m.set_params(n_jobs=n_jobs)
            if mode == "reg":
                return np.asarray(m.predict(x_te), dtype=np.float64)
            if mode == "clf":
                return np.asarray(m.predict_proba(x_te), dtype=np.float64)
            # IsolationForest: negate score_samples so higher == more anomalous (matching ArborSum).
            return np.asarray(-m.score_samples(x_iso), dtype=np.float64)

        p1_ms, _ = _time_median_ms(warmups, repeats, lambda: eval_fn(model, 1))
        pnt_ms, preds = _time_median_ms(warmups, repeats, lambda: eval_fn(model, threads_nt))
        pp = _save_f64(work_dir / f"sklearn_{case_id}.f64", preds.reshape(-1))
        ens_entries.append(
            {
                "case_id": case_id,
                "train_1t_ms": t1_ms,
                "train_nt_ms": tnt_ms,
                "predict_1t_ms": p1_ms,
                "predict_nt_ms": pnt_ms,
                "pred_path": pp,
            }
        )

    run_sk_ens(
        "rf-reg",
        lambda nj: RandomForestRegressor(
            n_estimators=n_trees,
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            max_features="sqrt",
            n_jobs=nj,
            random_state=seed,
        ),
        y_reg,
        "reg",
    )
    run_sk_ens(
        "rf-clf",
        lambda nj: RandomForestClassifier(
            n_estimators=n_trees,
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            max_features="sqrt",
            n_jobs=nj,
            random_state=seed,
        ),
        y_cls,
        "clf",
    )
    run_sk_ens(
        "et-reg",
        lambda nj: ExtraTreesRegressor(
            n_estimators=n_trees,
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            max_features="sqrt",
            n_jobs=nj,
            random_state=seed,
        ),
        y_reg,
        "reg",
    )
    run_sk_ens(
        "et-clf",
        lambda nj: ExtraTreesClassifier(
            n_estimators=n_trees,
            max_depth=max_depth,
            min_samples_leaf=min_leaf,
            max_features="sqrt",
            n_jobs=nj,
            random_state=seed,
        ),
        y_cls,
        "clf",
    )
    run_sk_ens(
        "isolation-forest",
        lambda nj: IsolationForest(
            n_estimators=iso_trees,
            max_samples=min(256, iso_n),
            n_jobs=nj,
            random_state=seed,
        ),
        None,
        "iso",
    )

    return {"cart": cart_entries, "ensembles": ens_entries}


# ============================================================================
# Suite 3: TreeSHAP & Interactions (upstream `shap` + LGB + XGB on identical models)
# ============================================================================


def _run_shap_suite(req: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    import lightgbm as lgb
    import shap
    import xgboost as xgb

    cfg = req["shap"]
    n_train = int(cfg["n_train"])
    n_eval = int(cfg["n_eval"])
    n_bg = int(cfg["n_bg"])
    n_cols = int(cfg["n_cols"])
    n_trees = int(cfg["n_trees"])
    max_depth = int(cfg["max_depth"])
    threads_nt = int(req["threads_nt"])
    warmups = int(req["warmups"])
    repeats = int(req["repeats"])
    seed = int(req["seed"])

    x_train = _load_f32(cfg["x_train_f32"], (n_train, n_cols))
    y_train = _load_f32(cfg["y_train_f32"], (n_train,))
    x_eval = _load_f32(cfg["x_eval_f32"], (n_eval, n_cols))
    x_bg = _load_f32(cfg["x_bg_f32"], (n_bg, n_cols))

    # Train one LightGBM model and one XGBoost model, save both for exact ArborSum import.
    lgb_model = lgb.train(
        {
            "objective": "regression",
            "num_leaves": min(31, (1 << max_depth) - 1),
            "max_depth": max_depth,
            "learning_rate": 0.1,
            "lambda_l2": 1.0,
            "min_data_in_leaf": 10,
            "deterministic": True,
            "seed": seed,
            "num_threads": threads_nt,
            "verbose": -1,
        },
        lgb.Dataset(x_train, label=y_train, free_raw_data=False),
        num_boost_round=n_trees,
    )
    lgb_model_path = work_dir / "shap_lgb_model.txt"
    lgb_model.save_model(str(lgb_model_path))

    xgb_model = xgb.train(
        {
            "objective": "reg:squarederror",
            "tree_method": "hist",
            "grow_policy": "lossguide",
            "max_leaves": min(31, (1 << max_depth) - 1),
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
    xgb_model_path = work_dir / "shap_xgb_model.json"
    xgb_model.save_model(str(xgb_model_path))

    # Reload from saved model files so Python rivals evaluate the EXACT serialized tree parameters.
    lgb_reloaded = lgb.Booster(model_file=str(lgb_model_path))
    xgb_reloaded = xgb.Booster()
    xgb_reloaded.load_model(str(xgb_model_path))
    dm_eval = xgb.DMatrix(x_eval)

    # 1. LightGBM pred_contrib (1T & NT)
    lgb_pc_1t_ms, lgb_pc = _time_median_ms(
        warmups, repeats, lambda: lgb_reloaded.predict(x_eval, pred_contrib=True, num_threads=1)
    )
    lgb_pc_nt_ms, _ = _time_median_ms(
        warmups,
        repeats,
        lambda: lgb_reloaded.predict(x_eval, pred_contrib=True, num_threads=threads_nt),
    )
    lgb_pc_path = _save_f64(work_dir / "shap_lgb_pred_contrib.f64", np.asarray(lgb_pc))

    # 2. upstream `shap` C++ TreeExplainer on LightGBM (PathDependent, Interventional, Interactions)
    exp_lgb_pd = shap.TreeExplainer(lgb_reloaded, feature_perturbation="tree_path_dependent")
    shap_lgb_pd_ms, shap_lgb_pd_vals = _time_median_ms(
        warmups, repeats, lambda: exp_lgb_pd.shap_values(x_eval)
    )
    shap_lgb_pd_bias = float(np.asarray(exp_lgb_pd.expected_value).reshape(-1)[0])
    shap_lgb_pd_full = np.concatenate(
        [
            np.asarray(shap_lgb_pd_vals, dtype=np.float64),
            np.full((n_eval, 1), shap_lgb_pd_bias, dtype=np.float64),
        ],
        axis=1,
    )
    shap_lgb_pd_path = _save_f64(work_dir / "shap_lgb_pd.f64", shap_lgb_pd_full)

    exp_lgb_int = shap.TreeExplainer(
        lgb_reloaded, data=x_bg, feature_perturbation="interventional"
    )
    shap_lgb_int_ms, shap_lgb_int_vals = _time_median_ms(
        warmups, repeats, lambda: exp_lgb_int.shap_values(x_eval)
    )
    shap_lgb_int_bias = float(np.asarray(exp_lgb_int.expected_value).reshape(-1)[0])
    shap_lgb_int_full = np.concatenate(
        [
            np.asarray(shap_lgb_int_vals, dtype=np.float64),
            np.full((n_eval, 1), shap_lgb_int_bias, dtype=np.float64),
        ],
        axis=1,
    )
    shap_lgb_int_path = _save_f64(work_dir / "shap_lgb_interventional.f64", shap_lgb_int_full)

    shap_lgb_inter_ms, shap_lgb_inter = _time_median_ms(
        warmups, repeats, lambda: exp_lgb_pd.shap_interaction_values(x_eval)
    )
    # Pack as `(n_eval, P*P + 1)` with bias at index `P*P` to match ArborSum `ShapInteractionLayout`.
    shap_lgb_inter_flat = np.concatenate(
        [
            np.asarray(shap_lgb_inter, dtype=np.float64).reshape(n_eval, n_cols * n_cols),
            np.full((n_eval, 1), shap_lgb_pd_bias, dtype=np.float64),
        ],
        axis=1,
    )
    shap_lgb_inter_path = _save_f64(work_dir / "shap_lgb_interactions.f64", shap_lgb_inter_flat)

    # 3. XGBoost pred_contribs & pred_interactions (1T & NT)
    xgb_reloaded.set_param({"nthread": 1})
    xgb_pc_1t_ms, xgb_pc = _time_median_ms(
        warmups, repeats, lambda: xgb_reloaded.predict(dm_eval, pred_contribs=True)
    )
    xgb_reloaded.set_param({"nthread": threads_nt})
    xgb_pc_nt_ms, _ = _time_median_ms(
        warmups, repeats, lambda: xgb_reloaded.predict(dm_eval, pred_contribs=True)
    )
    xgb_pc_path = _save_f64(work_dir / "shap_xgb_pred_contribs.f64", np.asarray(xgb_pc))

    xgb_reloaded.set_param({"nthread": 1})
    xgb_pi_1t_ms, xgb_pi = _time_median_ms(
        warmups, repeats, lambda: xgb_reloaded.predict(dm_eval, pred_interactions=True)
    )
    xgb_reloaded.set_param({"nthread": threads_nt})
    xgb_pi_nt_ms, _ = _time_median_ms(
        warmups, repeats, lambda: xgb_reloaded.predict(dm_eval, pred_interactions=True)
    )
    xgb_pi_arr = np.asarray(xgb_pi, dtype=np.float64)
    xgb_pi_flat = np.concatenate(
        [
            xgb_pi_arr[:, :n_cols, :n_cols].reshape(n_eval, n_cols * n_cols),
            xgb_pi_arr[:, n_cols, n_cols].reshape(n_eval, 1),
        ],
        axis=1,
    )
    xgb_pi_path = _save_f64(work_dir / "shap_xgb_pred_interactions.f64", xgb_pi_flat)

    # 4. upstream `shap` C++ TreeExplainer on XGBoost (PathDependent + Interactions)
    exp_xgb_pd = shap.TreeExplainer(xgb_reloaded, feature_perturbation="tree_path_dependent")
    shap_xgb_pd_ms, shap_xgb_pd_vals = _time_median_ms(
        warmups, repeats, lambda: exp_xgb_pd.shap_values(x_eval)
    )
    shap_xgb_pd_bias = float(np.asarray(exp_xgb_pd.expected_value).reshape(-1)[0])
    shap_xgb_pd_full = np.concatenate(
        [
            np.asarray(shap_xgb_pd_vals, dtype=np.float64),
            np.full((n_eval, 1), shap_xgb_pd_bias, dtype=np.float64),
        ],
        axis=1,
    )
    shap_xgb_pd_path = _save_f64(work_dir / "shap_xgb_pd.f64", shap_xgb_pd_full)

    shap_xgb_inter_ms, shap_xgb_inter = _time_median_ms(
        warmups, repeats, lambda: exp_xgb_pd.shap_interaction_values(x_eval)
    )
    shap_xgb_inter_flat = np.concatenate(
        [
            np.asarray(shap_xgb_inter, dtype=np.float64).reshape(n_eval, n_cols * n_cols),
            np.full((n_eval, 1), shap_xgb_pd_bias, dtype=np.float64),
        ],
        axis=1,
    )
    shap_xgb_inter_path = _save_f64(work_dir / "shap_xgb_interactions.f64", shap_xgb_inter_flat)

    # 5. Multi-output & scalar oblivious TreeSHAP / Interactions / Interventional timing references
    cb_mc_shap_1t_ms: float | None = None
    cb_mc_shap_nt_ms: float | None = None
    shap_cb_mc_1t_ms: float | None = None
    cb_mc_inter_1t_ms: float | None = None
    cb_mc_inter_nt_ms: float | None = None
    cb_reg_inter_1t_ms: float | None = None
    cb_reg_inter_nt_ms: float | None = None
    shap_cb_reg_int_1t_ms: float | None = None
    if cfg.get("y_mc_train_f32"):
        import catboost as cb

        y_mc_train = _load_f32(cfg["y_mc_train_f32"], (n_train,)).astype(np.int32)
        cb_mc_model = cb.CatBoost(
            {
                "loss_function": "MultiClass",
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
        cb_mc_model.fit(x_train, y_mc_train)
        eval_pool = cb.Pool(x_eval)
        cb_mc_shap_1t_ms, _ = _time_median_ms(
            warmups,
            repeats,
            lambda: cb_mc_model.get_feature_importance(
                eval_pool, type="ShapValues", thread_count=1
            ),
        )
        cb_mc_shap_nt_ms, _ = _time_median_ms(
            warmups,
            repeats,
            lambda: cb_mc_model.get_feature_importance(
                eval_pool, type="ShapValues", thread_count=threads_nt
            ),
        )
        try:
            exp_cb_mc = shap.TreeExplainer(
                cb_mc_model, feature_perturbation="tree_path_dependent"
            )
            shap_cb_mc_1t_ms, _ = _time_median_ms(
                warmups, repeats, lambda: exp_cb_mc.shap_values(x_eval)
            )
        except Exception:
            shap_cb_mc_1t_ms = None
        try:
            cb_mc_inter_1t_ms, _ = _time_median_ms(
                warmups,
                repeats,
                lambda: cb_mc_model.get_feature_importance(
                    eval_pool, type="ShapInteractionValues", thread_count=1
                ),
            )
            cb_mc_inter_nt_ms, _ = _time_median_ms(
                warmups,
                repeats,
                lambda: cb_mc_model.get_feature_importance(
                    eval_pool, type="ShapInteractionValues", thread_count=threads_nt
                ),
            )
        except Exception:
            cb_mc_inter_1t_ms = None
            cb_mc_inter_nt_ms = None

        # Matched CatBoost oblivious regression model for interactions & interventional reference.
        try:
            cb_reg_model = cb.CatBoost(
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
            cb_reg_model.fit(x_train, y_train)
            try:
                cb_reg_inter_1t_ms, _ = _time_median_ms(
                    warmups,
                    repeats,
                    lambda: cb_reg_model.get_feature_importance(
                        eval_pool, type="ShapInteractionValues", thread_count=1
                    ),
                )
                cb_reg_inter_nt_ms, _ = _time_median_ms(
                    warmups,
                    repeats,
                    lambda: cb_reg_model.get_feature_importance(
                        eval_pool, type="ShapInteractionValues", thread_count=threads_nt
                    ),
                )
            except Exception:
                cb_reg_inter_1t_ms = None
                cb_reg_inter_nt_ms = None
            try:
                exp_cb_int = shap.TreeExplainer(
                    cb_reg_model, data=x_bg, feature_perturbation="interventional"
                )
                shap_cb_reg_int_1t_ms, _ = _time_median_ms(
                    warmups, repeats, lambda: exp_cb_int.shap_values(x_eval)
                )
            except Exception:
                shap_cb_reg_int_1t_ms = None
        except Exception:
            pass

    return {
        "lgb_model_path": str(lgb_model_path),
        "xgb_model_path": str(xgb_model_path),
        "lgb_pred_contrib_path": lgb_pc_path,
        "lgb_pred_contrib_1t_ms": lgb_pc_1t_ms,
        "lgb_pred_contrib_nt_ms": lgb_pc_nt_ms,
        "shap_lgb_pd_path": shap_lgb_pd_path,
        "shap_lgb_pd_1t_ms": shap_lgb_pd_ms,
        "shap_lgb_int_path": shap_lgb_int_path,
        "shap_lgb_int_1t_ms": shap_lgb_int_ms,
        "shap_lgb_inter_path": shap_lgb_inter_path,
        "shap_lgb_inter_1t_ms": shap_lgb_inter_ms,
        "xgb_pred_contribs_path": xgb_pc_path,
        "xgb_pred_contribs_1t_ms": xgb_pc_1t_ms,
        "xgb_pred_contribs_nt_ms": xgb_pc_nt_ms,
        "xgb_pred_interactions_path": xgb_pi_path,
        "xgb_pred_interactions_1t_ms": xgb_pi_1t_ms,
        "xgb_pred_interactions_nt_ms": xgb_pi_nt_ms,
        "shap_xgb_pd_path": shap_xgb_pd_path,
        "shap_xgb_pd_1t_ms": shap_xgb_pd_ms,
        "shap_xgb_inter_path": shap_xgb_inter_path,
        "shap_xgb_inter_1t_ms": shap_xgb_inter_ms,
        "cb_mc_shap_1t_ms": cb_mc_shap_1t_ms,
        "cb_mc_shap_nt_ms": cb_mc_shap_nt_ms,
        "shap_cb_mc_1t_ms": shap_cb_mc_1t_ms,
        "cb_mc_inter_1t_ms": cb_mc_inter_1t_ms,
        "cb_mc_inter_nt_ms": cb_mc_inter_nt_ms,
        "cb_reg_inter_1t_ms": cb_reg_inter_1t_ms,
        "cb_reg_inter_nt_ms": cb_reg_inter_nt_ms,
        "shap_cb_reg_int_1t_ms": shap_cb_reg_int_1t_ms,
    }


# ============================================================================
# Suite 4: Elementary Math Kernels (`kernels::math`) vs NumPy / SciPy
# ============================================================================


def _run_math_suite(req: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    cfg = req["math"]
    n_elems = int(cfg["n_elems"])
    warmups = int(req["warmups"])
    repeats = int(req["repeats"])

    x_exp = _load_f64(cfg["x_exp_f64"], (n_elems,))
    x_ln = _load_f64(cfg["x_ln_f64"], (n_elems,))
    x_ln1p = _load_f64(cfg["x_ln1p_f64"], (n_elems,))
    x_sig = _load_f64(cfg["x_sigmoid_f64"], (n_elems,))

    entries: list[dict[str, Any]] = []

    def run_op(
        kernel: str,
        rival: str,
        fn: Callable[[], np.ndarray],
        filename: str,
    ) -> None:
        t_ms, arr = _time_median_ms(warmups, repeats, fn)
        out_path = _save_f64(work_dir / filename, np.asarray(arr, dtype=np.float64))
        entries.append(
            {
                "kernel": kernel,
                "rival_engine": rival,
                "rival_1t_ms": t_ms,
                "out_path": out_path,
            }
        )

    run_op("exp_f64", "numpy.exp", lambda: np.exp(x_exp), "math_numpy_exp.f64")
    run_op("ln_f64", "numpy.log", lambda: np.log(x_ln), "math_numpy_ln.f64")
    run_op("ln_1p_f64", "numpy.log1p", lambda: np.log1p(x_ln1p), "math_numpy_ln1p.f64")

    try:
        from scipy.special import expit

        run_op(
            "sigmoid_pair_f64",
            "scipy.special.expit",
            lambda: expit(x_sig),
            "math_scipy_expit.f64",
        )
    except Exception:
        # Fallback pure-NumPy overflow-free sigmoid when SciPy is unavailable.
        def _np_sigmoid() -> np.ndarray:
            pos = x_sig >= 0.0
            out = np.empty_like(x_sig)
            out[pos] = 1.0 / (1.0 + np.exp(-x_sig[pos]))
            ex = np.exp(x_sig[~pos])
            out[~pos] = ex / (1.0 + ex)
            return out

        run_op(
            "sigmoid_pair_f64",
            "numpy.sigmoid",
            _np_sigmoid,
            "math_numpy_sigmoid.f64",
        )

    return {"entries": entries}


def main() -> int:
    if len(sys.argv) != 3:
        sys.stderr.write("usage: rival_driver.py <request.json> <response.json>\n")
        return 2

    req_path = Path(sys.argv[1])
    resp_path = Path(sys.argv[2])
    req = json.loads(req_path.read_text(encoding="utf-8"))
    work_dir = Path(req["work_dir"])
    work_dir.mkdir(parents=True, exist_ok=True)

    resp: dict[str, Any] = {"versions": _detect_versions()}
    if "gbdt" in req and req["gbdt"] is not None:
        resp["gbdt"] = _run_gbdt_suite(req, work_dir)
    if "forest" in req and req["forest"] is not None:
        resp["forest"] = _run_forest_suite(req, work_dir)
    if "shap" in req and req["shap"] is not None:
        resp["shap"] = _run_shap_suite(req, work_dir)
    if "math" in req and req["math"] is not None:
        resp["math"] = _run_math_suite(req, work_dir)

    resp_path.write_text(json.dumps(resp, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
