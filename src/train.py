"""Multi-model training, recall-first threshold tuning, calibration and artifacts.

Pipeline order (no data leakage):
1. Tune and compare models with StratifiedGroupKFold CV on the train split only.
2. Fit each candidate on train, tune its threshold on the validation split.
3. Select the winner (highest validation PR-AUC among models that meet the
   recall floor at their tuned threshold; tie-break by F2).
4. Fit an isotonic calibrator on validation around the frozen model; apply it only when
   out-of-fold validation Brier/ECE improve and the recall floor still holds.
5. Evaluate the locked model once on the untouched hold-out test split.
6. Save artifacts, figures, SHAP explanations and factual reports.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src import __version__
from src import evaluate as ev
from src import explain as ex
from src.features import FEATURE_COLUMNS, ORBITAL_INPUT_COLUMNS, build_physical_features
from src.split_data import assert_no_group_overlap, load_splits, make_cv_splitter
from src.utils import (
    config_paths,
    ensure_project_dirs,
    get_logger,
    load_config,
    read_json,
    set_seed,
    utc_now_iso,
    write_json,
)

MODEL_NAMES = ["logistic_regression", "random_forest", "xgboost", "lightgbm"]


def scale_pos_weight_value(y: np.ndarray | pd.Series) -> float:
    """Positive class weight = negatives / positives computed inside the training fold."""
    truth = np.asarray(y, dtype=int)
    positives = int(truth.sum())
    negatives = int(len(truth) - positives)
    if positives == 0 or negatives == 0:
        return 1.0
    return float(negatives / positives)


def make_preprocessor(model_name: str) -> Pipeline:
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if model_name == "logistic_regression":
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def make_estimator(model_name: str, params: dict[str, Any], scale_pos_weight: float, seed: int) -> Any:
    p = dict(params)
    if model_name == "logistic_regression":
        return LogisticRegression(
            C=float(p.get("C", 1.0)),
            max_iter=int(p.get("max_iter", 2000)),
            class_weight="balanced",
            random_state=seed,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(p.get("n_estimators", 500)),
            max_depth=None if p.get("max_depth") is None else int(p["max_depth"]),
            min_samples_leaf=int(p.get("min_samples_leaf", 2)),
            max_features=p.get("max_features", "sqrt"),
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=int(p.get("n_jobs", -1)),
        )
    if model_name == "xgboost":
        return XGBClassifier(
            n_estimators=int(p.get("n_estimators", 400)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            max_depth=int(p.get("max_depth", 5)),
            min_child_weight=float(p.get("min_child_weight", 2.0)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            reg_lambda=float(p.get("reg_lambda", 1.0)),
            scale_pos_weight=float(scale_pos_weight),
            tree_method="hist",
            eval_metric="aucpr",
            random_state=seed,
            n_jobs=int(p.get("n_jobs", -1)),
            verbosity=0,
        )
    if model_name == "lightgbm":
        return LGBMClassifier(
            n_estimators=int(p.get("n_estimators", 400)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            num_leaves=int(p.get("num_leaves", 31)),
            max_depth=int(p.get("max_depth", -1)),
            min_child_samples=int(p.get("min_child_samples", 20)),
            subsample=float(p.get("subsample", 0.8)),
            subsample_freq=int(p.get("subsample_freq", 1)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            reg_lambda=float(p.get("reg_lambda", 0.0)),
            scale_pos_weight=float(scale_pos_weight),
            random_state=seed,
            n_jobs=int(p.get("n_jobs", 1)),
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
    raise ValueError(f"Unknown model: {model_name}")


def build_pipeline(model_name: str, params: dict[str, Any], scale_pos_weight: float, seed: int) -> Pipeline:
    return Pipeline(
        [
            ("preprocess", make_preprocessor(model_name)),
            ("classifier", make_estimator(model_name, params, scale_pos_weight, seed)),
        ]
    )


def tune_model(
    name: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
    log: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Optuna TPE search maximizing mean grouped-CV PR-AUC on the train split."""
    training_cfg = cfg["training"]
    base = dict(training_cfg["models"][name])
    tuning_cfg = training_cfg.get("tuning", {}) or {}
    space = (training_cfg.get("tuning_space") or {}).get(name)
    if not tuning_cfg.get("enabled", False) or not space:
        return base, {"tuned": False, "note": "tuning disabled or no search space for this model"}

    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    splitter = StratifiedGroupKFold(n_splits=int(training_cfg["cv_folds"]), shuffle=True, random_state=seed)
    folds = list(splitter.split(X_train, y_train, groups_train))

    def objective(trial: Any) -> float:
        params = dict(base)
        for key, spec in space.items():
            kind = spec["type"]
            if kind == "int":
                params[key] = trial.suggest_int(key, int(spec["low"]), int(spec["high"]), step=int(spec.get("step", 1)))
            elif kind == "float":
                params[key] = trial.suggest_float(key, float(spec["low"]), float(spec["high"]), log=bool(spec.get("log", False)))
            else:
                raise ValueError(f"Unsupported tuning space type: {kind}")
        scores = []
        for tr_idx, va_idx in folds:
            pipe = build_pipeline(name, params, scale_pos_weight_value(y_train[tr_idx]), seed)
            pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            prob = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]
            scores.append(float(average_precision_score(y_train[va_idx], prob)))
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    started = time.time()
    study.optimize(
        objective,
        n_trials=int(tuning_cfg.get("n_trials", 10)),
        timeout=float(tuning_cfg.get("timeout_seconds", 300)),
    )
    best_params = dict(base)
    best_params.update(study.best_params)
    info = {
        "tuned": True,
        "framework": "optuna-tpe",
        "objective": "mean grouped-CV PR-AUC on the train split",
        "n_trials_planned": int(tuning_cfg.get("n_trials", 10)),
        "n_trials_completed": int(len(study.trials)),
        "best_cv_pr_auc": float(study.best_value),
        "elapsed_seconds": round(time.time() - started, 2),
        "search_space": space,
        "baseline_params": base,
        "best_params": best_params,
    }
    log.info("Tuned %s: %d trials, best CV PR-AUC=%.4f in %.1fs", name, len(study.trials), study.best_value, info["elapsed_seconds"])
    return best_params, info


def run_cv(
    name: str,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    cfg: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Grouped stratified K-fold CV on the train split with out-of-fold metrics."""
    training_cfg = cfg["training"]
    fbeta = float(training_cfg["fbeta"])
    recall_floor = float(training_cfg["recall_floor"])
    splitter = make_cv_splitter(int(training_cfg["cv_folds"]), seed)
    oof = np.full(len(y_train), np.nan, dtype=float)
    fold_rows: list[dict[str, Any]] = []
    for fold, (tr_idx, va_idx) in enumerate(splitter.split(X_train, y_train, groups_train), start=1):
        if set(groups_train[tr_idx].tolist()) & set(groups_train[va_idx].tolist()):
            raise RuntimeError(f"Entity leakage detected in CV fold {fold} for {name}")
        pipe = build_pipeline(name, params, scale_pos_weight_value(y_train[tr_idx]), seed)
        pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        prob = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]
        oof[va_idx] = prob
        fold_rows.append(
            {
                "fold": fold,
                "n_train": int(len(tr_idx)),
                "n_val": int(len(va_idx)),
                "n_pha_val": int(np.asarray(y_train[va_idx]).sum()),
                "pr_auc": float(average_precision_score(y_train[va_idx], prob)),
                "roc_auc": float(roc_auc_score(y_train[va_idx], prob)),
            }
        )
    if np.isnan(oof).any():
        raise RuntimeError(f"Out-of-fold predictions incomplete for {name}")
    threshold, threshold_meta = ev.tune_threshold(y_train, oof, recall_floor=recall_floor, fbeta=fbeta)
    oof_metrics = ev.compute_metrics(y_train, oof, threshold, fbeta)
    pr_scores = [row["pr_auc"] for row in fold_rows]
    roc_scores = [row["roc_auc"] for row in fold_rows]
    return {
        "model": name,
        "params": params,
        "cv_folds": len(fold_rows),
        "folds": fold_rows,
        "fold_pr_auc_mean": float(np.mean(pr_scores)),
        "fold_pr_auc_std": float(np.std(pr_scores)),
        "fold_roc_auc_mean": float(np.mean(roc_scores)),
        "fold_roc_auc_std": float(np.std(roc_scores)),
        "oof": {"threshold": threshold, "threshold_meta": threshold_meta, **oof_metrics},
    }


def fit_on_train(
    name: str,
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    seed: int,
) -> Pipeline:
    pipe = build_pipeline(name, params, scale_pos_weight_value(y_train), seed)
    pipe.fit(X_train, y_train)
    return pipe


def validate_candidate(
    pipe: Pipeline,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    training_cfg = cfg["training"]
    fbeta = float(training_cfg["fbeta"])
    recall_floor = float(training_cfg["recall_floor"])
    probs = pipe.predict_proba(X_val)[:, 1]
    threshold, threshold_meta = ev.tune_threshold(y_val, probs, recall_floor=recall_floor, fbeta=fbeta)
    metrics = ev.compute_metrics(y_val, probs, threshold, fbeta)
    return {"metrics": metrics, "threshold_meta": threshold_meta}


def _strip_arrays(calibration: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in calibration.items()
        if isinstance(value, (str, int, float, bool, dict, list, type(None)))
    }


def train_pipeline(cfg: dict[str, Any], log: Any = None) -> int:
    seed = int(cfg["seed"])
    set_seed(seed)
    log = log or get_logger("train")
    paths = ensure_project_dirs(cfg)
    models_dir = paths["models_dir"]
    figures_dir = paths["figures_dir"]
    reports_dir = paths["reports_dir"]

    dataset_path = paths["processed_dataset"]
    if not dataset_path.exists():
        log.error("Processed dataset not found: %s. Run `python -m src.features` first.", dataset_path)
        return 2
    dataset = pd.read_parquet(dataset_path)
    split_manifest_path = paths["splits_dir"] / "split_manifest.json"
    if not split_manifest_path.exists():
        log.error("Split manifest not found. Run `python -m src.split_data` first.")
        return 2
    row_splits, split_manifest = load_splits(dataset, paths["splits_dir"], cfg["split"]["group_column"])
    eda = read_json(reports_dir / "eda_summary.json") or {}

    groups_all = dataset["neo_reference_id"].astype(str).to_numpy()
    train_rows, val_rows, test_rows = row_splits["train"], row_splits["val"], row_splits["test"]
    assert_no_group_overlap(
        {
            "train": set(groups_all[train_rows].tolist()),
            "val": set(groups_all[val_rows].tolist()),
            "test": set(groups_all[test_rows].tolist()),
        }
    )

    X_all = build_physical_features(dataset, cfg.get("physics"))[FEATURE_COLUMNS]
    orbital_defaults: dict[str, float] = {}
    for column in ORBITAL_INPUT_COLUMNS:
        if column in dataset.columns:
            median_value = pd.to_numeric(dataset.iloc[train_rows][column], errors="coerce").median()
            if pd.notna(median_value):
                orbital_defaults[column] = float(median_value)
    y_all = dataset["is_hazardous"].astype(int).to_numpy()
    df_test = dataset.iloc[test_rows].reset_index(drop=True)

    X_train = X_all.iloc[train_rows].reset_index(drop=True)
    y_train = y_all[train_rows]
    groups_train = groups_all[train_rows]
    X_val = X_all.iloc[val_rows].reset_index(drop=True)
    y_val = y_all[val_rows]
    X_test = X_all.iloc[test_rows].reset_index(drop=True)
    y_test = y_all[test_rows]

    training_cfg = cfg["training"]
    recall_floor = float(training_cfg["recall_floor"])
    circuit_breaker = float(training_cfg["circuit_breaker_recall"])
    fbeta = float(training_cfg["fbeta"])

    log.info(
        "Train rows=%d (PHA=%d) | Val rows=%d (PHA=%d) | Test rows=%d (PHA=%d) | features=%d",
        len(y_train), int(y_train.sum()), len(y_val), int(y_val.sum()), len(y_test), int(y_test.sum()), len(FEATURE_COLUMNS),
    )

    # Phase A: tuning + CV comparison on the train split, then validation fit.
    tuning_info: dict[str, Any] = {}
    cv_results: list[dict[str, Any]] = []
    validation_results: dict[str, Any] = {}
    candidates: dict[str, dict[str, Any]] = {}
    for name in MODEL_NAMES:
        params, tinfo = tune_model(name, X_train, y_train, groups_train, cfg, seed, log)
        tuning_info[name] = tinfo
        cv_summary = run_cv(name, params, X_train, y_train, groups_train, cfg, seed)
        cv_summary["tuning"] = {
            "tuned": bool(tinfo.get("tuned", False)),
            "n_trials_completed": tinfo.get("n_trials_completed"),
            "best_cv_pr_auc": tinfo.get("best_cv_pr_auc"),
        }
        cv_results.append(cv_summary)
        pipe = fit_on_train(name, params, X_train, y_train, seed)
        val_result = validate_candidate(pipe, X_val, y_val, cfg)
        candidates[name] = {"pipeline": pipe, "params": params}
        validation_results[name] = val_result
        m = val_result["metrics"]
        log.info(
            "[%s] CV PR-AUC=%.4f | OOF PR-AUC=%.4f | Val PR-AUC=%.4f Recall=%.4f Precision=%.4f F2=%.4f FN=%d tau=%.5f (floor met=%s)",
            name, cv_summary["fold_pr_auc_mean"], cv_summary["oof"]["pr_auc"], m["pr_auc"], m["recall"], m["precision"],
            m["fbeta_score"], m["false_negatives"], m["threshold"], val_result["threshold_meta"]["recall_floor_met"],
        )

    def selection_key(name: str) -> tuple[int, float, float]:
        result = validation_results[name]
        metrics = result["metrics"]
        floor_met = 1 if result["threshold_meta"]["recall_floor_met"] else 0
        return (floor_met, float(metrics["pr_auc"]), float(metrics["fbeta_score"]))

    selected = max(MODEL_NAMES, key=selection_key)
    selected_pipe = candidates[selected]["pipeline"]
    selected_params = candidates[selected]["params"]
    selection_reason = (
        f"Highest validation PR-AUC ({validation_results[selected]['metrics']['pr_auc']:.4f}) among models that reach "
        f"the recall floor at their validation-tuned threshold; tie-break is validation F2."
    )
    log.info("Selected model: %s (%s)", selected, selection_reason)

    # Phase B: probability calibration on validation (frozen base model).
    cal_cfg = training_cfg["calibration"]
    method = str(cal_cfg["method"])
    n_bins = int(cal_cfg["n_bins_ece"])
    cal_eval = ev.evaluate_calibration(selected_pipe, X_val, y_val, method=method, n_bins=n_bins, seed=seed)
    raw_val_probs = cal_eval["raw_val_probs"]
    calibrated_val_probs = cal_eval["calibrated_val_probs"]
    in_sample_ece, _ = ev.expected_calibration_error(y_val, calibrated_val_probs, n_bins)
    in_sample_brier = float(np.mean((calibrated_val_probs - y_val) ** 2))

    brier_improved = cal_eval["calibrated_oof_val_brier"] < cal_eval["raw_val_brier"]
    brier_tolerable = cal_eval["calibrated_oof_val_brier"] <= cal_eval["raw_val_brier"] * 1.02
    ece_improved = cal_eval["calibrated_oof_val_ece"] < cal_eval["raw_val_ece"]
    apply_calibration = bool(brier_tolerable and ece_improved)
    if apply_calibration and brier_improved:
        reason = (
            f"Out-of-fold validation calibration improved Brier ({cal_eval['raw_val_brier']:.6f} -> {cal_eval['calibrated_oof_val_brier']:.6f}) "
            f"and ECE ({cal_eval['raw_val_ece']:.6f} -> {cal_eval['calibrated_oof_val_ece']:.6f})."
        )
    elif apply_calibration:
        reason = (
            f"Calibration was applied: out-of-fold validation ECE improved ({cal_eval['raw_val_ece']:.6f} -> {cal_eval['calibrated_oof_val_ece']:.6f}) "
            f"and Brier stayed within the 2% tolerance ({cal_eval['raw_val_brier']:.6f} -> {cal_eval['calibrated_oof_val_brier']:.6f})."
        )
    else:
        reason = (
            f"Calibration was not applied: Brier {cal_eval['raw_val_brier']:.6f} -> {cal_eval['calibrated_oof_val_brier']:.6f}, "
            f"ECE {cal_eval['raw_val_ece']:.6f} -> {cal_eval['calibrated_oof_val_ece']:.6f} "
            f"(needs ECE to improve and Brier to stay within 2%)."
        )
    log.info("Calibration decision: applied=%s | %s", apply_calibration, reason)

    calibrator = cal_eval["calibrator"] if apply_calibration else None
    final_val_probs = calibrated_val_probs if apply_calibration else raw_val_probs

    # Phase C: threshold tuning on validation only.
    threshold, threshold_meta = ev.tune_threshold(y_val, final_val_probs, recall_floor=recall_floor, fbeta=fbeta)
    if apply_calibration and not threshold_meta["recall_floor_met"]:
        log.warning("Calibrated probabilities cannot meet the recall floor on validation; reverting to raw probabilities.")
        apply_calibration = False
        calibrator = None
        reason = "Calibration was reverted because no calibrated threshold reaches the recall floor on validation."
        final_val_probs = raw_val_probs
        threshold, threshold_meta = ev.tune_threshold(y_val, final_val_probs, recall_floor=recall_floor, fbeta=fbeta)

    val_final_metrics = ev.compute_metrics(y_val, final_val_probs, threshold, fbeta)
    if val_final_metrics["recall"] < circuit_breaker:
        log.error(
            "CIRCUIT BREAKER: validation recall %.4f is below %.2f. Training aborted; no artifacts were overwritten.",
            val_final_metrics["recall"], circuit_breaker,
        )
        return 1
    log.info(
        "Validation @ tau*=%.6f | Recall=%.4f Precision=%.4f F2=%.4f PR-AUC=%.4f FN=%d (floor met=%s)",
        threshold, val_final_metrics["recall"], val_final_metrics["precision"], val_final_metrics["fbeta_score"],
        val_final_metrics["pr_auc"], val_final_metrics["false_negatives"], threshold_meta["recall_floor_met"],
    )

    calibration_info = {
        "method": method,
        "applied": bool(apply_calibration),
        "reason": reason,
        "n_bins_ece": n_bins,
        "val": {
            "raw_ece": float(cal_eval["raw_val_ece"]),
            "raw_brier": float(cal_eval["raw_val_brier"]),
            "calibrated_oof_ece": float(cal_eval["calibrated_oof_val_ece"]),
            "calibrated_oof_brier": float(cal_eval["calibrated_oof_val_brier"]),
            "calibrated_in_sample_ece": float(in_sample_ece),
            "calibrated_in_sample_brier": float(in_sample_brier),
        },
    }

    watchlist_factor = float(cfg["serving"]["risk_tiers"]["watchlist_factor"])
    watchlist_threshold = round(float(threshold) * watchlist_factor, 6)
    tier_labels = dict(cfg["serving"]["risk_tiers"]["labels"])

    classifier_class = type(selected_pipe.named_steps["classifier"]).__name__
    feature_set = "v2_orbital" if "moid_au" in FEATURE_COLUMNS else "v1_telemetry"
    threshold_info = {
        "threshold": float(threshold),
        "watchlist_threshold": float(watchlist_threshold),
        "watchlist_factor": watchlist_factor,
        "recall_floor": recall_floor,
        "fbeta": fbeta,
        "threshold_meta": threshold_meta,
        "calibrated": bool(apply_calibration),
        "model_name": selected,
        "model_class": classifier_class,
        "features": list(FEATURE_COLUMNS),
        "feature_set": feature_set,
        "orbital_defaults": orbital_defaults,
        "tier_labels": tier_labels,
        "tuned_on": "validation split only",
        "seed": seed,
        "tuned_at": utc_now_iso(),
    }

    # Phase D: locked single evaluation on the hold-out test split (no files written yet).
    raw_test_probs = selected_pipe.predict_proba(X_test)[:, 1]
    final_test_probs = np.asarray(calibrator.predict_proba(X_test)[:, 1], dtype=float) if calibrator is not None else raw_test_probs
    evaluation_result = ev.run_final_evaluation(
        cfg=cfg,
        pipeline=selected_pipe,
        calibrator=calibrator,
        threshold=float(threshold),
        X_test=X_test,
        y_test=y_test,
        df_test=df_test,
        probs_test=final_test_probs,
        model_name=selected,
        calibrated=bool(apply_calibration),
        calibration_info=calibration_info,
        write_outputs=False,
        log=log,
    )
    evaluation = evaluation_result["evaluation"]
    fn_frame = evaluation_result["false_negatives"]

    # Safety gate: overwrite the v1 baseline only when v2 keeps the recall floor
    # and improves hold-out PR-AUC and/or precision.
    baseline = read_json(reports_dir / "v1_baseline_metrics.json")
    candidate_test = evaluation["test_metrics"]
    if baseline and isinstance(baseline.get("test_metrics"), dict):
        base_test = baseline["test_metrics"]
        recall_ok = float(candidate_test["recall"]) >= recall_floor - 1e-12
        beats_pr_auc = float(candidate_test["pr_auc"]) > float(base_test["pr_auc"])
        beats_precision = float(candidate_test["precision"]) > float(base_test["precision"])
        accepted = bool(recall_ok and (beats_pr_auc or beats_precision))
        gate = {
            "baseline_source": "outputs/reports/v1_baseline_metrics.json",
            "recall_floor": recall_floor,
            "candidate_recall": float(candidate_test["recall"]),
            "recall_floor_met": bool(recall_ok),
            "beats_pr_auc": bool(beats_pr_auc),
            "beats_precision": bool(beats_precision),
            "accepted": accepted,
            "criterion": "hold-out recall >= recall_floor AND (PR-AUC > v1 PR-AUC OR precision > v1 precision)",
            "v1_test": {
                key: base_test.get(key)
                for key in ("recall", "precision", "f2", "pr_auc", "roc_auc", "false_negatives")
            },
            "v2_test": {
                key: candidate_test.get(key)
                for key in ("recall", "precision", "f2", "pr_auc", "roc_auc", "false_negatives")
            },
        }
        if not accepted:
            write_json(
                reports_dir / "v2_candidate_rejected.json",
                {
                    "generated_at": utc_now_iso(),
                    "feature_set": feature_set,
                    "features": list(FEATURE_COLUMNS),
                    "threshold": float(threshold),
                    "candidate_test": candidate_test,
                    "candidate_test_ece": evaluation["test_ece"],
                    "gate": gate,
                    "action": "v1 artifacts and reports kept; v2 not written",
                },
            )
            log.warning(
                "V2 SAFETY GATE REJECTED | v1 artifacts kept. v1 PR-AUC=%.4f Prec=%.4f | v2 PR-AUC=%.4f Prec=%.4f Recall=%.4f",
                float(base_test["pr_auc"]), float(base_test["precision"]),
                float(candidate_test["pr_auc"]), float(candidate_test["precision"]), float(candidate_test["recall"]),
            )
            return 3
        log.info(
            "V2 SAFETY GATE PASSED | v1 PR-AUC=%.4f Prec=%.4f -> v2 PR-AUC=%.4f Prec=%.4f Recall=%.4f",
            float(base_test["pr_auc"]), float(base_test["precision"]),
            float(candidate_test["pr_auc"]), float(candidate_test["precision"]), float(candidate_test["recall"]),
        )
        gate_meta = gate
    else:
        gate_meta = {"baseline_source": None, "accepted": True, "note": "No v1 baseline file found; v2 written."}

    # Phase E: gate passed. Save artifacts, hold-out outputs, SHAP and reports.
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_pipe, models_dir / "best_model.joblib")
    joblib.dump(selected_pipe.named_steps["preprocess"], models_dir / "preprocessor.joblib")
    joblib.dump(calibrator, models_dir / "calibrator.joblib")
    write_json(models_dir / "threshold.json", threshold_info)
    ev.persist_evaluation_outputs(
        cfg,
        y_test=y_test,
        probs_test=final_test_probs,
        raw_test=raw_test_probs,
        threshold=float(threshold),
        model_name=selected,
        evaluation=evaluation,
        fn_frame=fn_frame,
        log=log,
    )
    write_json(
        reports_dir / "v2_upgrade.json",
        {
            "generated_at": utc_now_iso(),
            "feature_set": feature_set,
            "features": list(FEATURE_COLUMNS),
            "orbital_defaults": orbital_defaults,
            "gate": gate_meta,
        },
    )

    # Phase F: SHAP explainability on the hold-out rows.
    shap_summary = ex.run_explainability(
        cfg, selected_pipe, X_test, y_background=y_test, probs_background=final_test_probs, log=log
    )

    # Phase G: metadata, model comparison and report.
    source = str(dataset["data_source"].iloc[0]) if "data_source" in dataset.columns else cfg["dataset"]["source"]
    library_versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "lightgbm": __import__("lightgbm").__version__,
        "xgboost": __import__("xgboost").__version__,
        "shap": __import__("shap").__version__,
        "joblib": joblib.__version__,
    }
    metadata = {
        "version": __version__,
        "trained_at": utc_now_iso(),
        "model_name": selected,
        "model_class": classifier_class,
        "seed": seed,
        "calibrated": bool(apply_calibration),
        "threshold": float(threshold),
        "watchlist_threshold": float(watchlist_threshold),
        "watchlist_factor": watchlist_factor,
        "tier_labels": tier_labels,
        "recall_floor": recall_floor,
        "circuit_breaker_recall": circuit_breaker,
        "fbeta": fbeta,
        "features": list(FEATURE_COLUMNS),
        "feature_set": feature_set,
        "orbital_defaults": orbital_defaults,
        "dataset": {
            "source": source,
            "rows": int(len(dataset)),
            "unique_asteroids": int(dataset["neo_reference_id"].nunique()),
            "pha_rows": int(dataset["is_hazardous"].sum()),
            "positive_rate_rows": float(dataset["is_hazardous"].mean()),
            "imbalance_ratio_rows": float((1.0 - dataset["is_hazardous"].mean()) / max(dataset["is_hazardous"].mean(), 1e-9)),
            "date_min": str(dataset["close_approach_date"].min()),
            "date_max": str(dataset["close_approach_date"].max()),
        },
        "splits": split_manifest["splits"],
        "validation": {
            "final_threshold": float(threshold),
            "final_metrics": val_final_metrics,
            "threshold_meta": threshold_meta,
            "candidates": {name: validation_results[name]["metrics"] for name in MODEL_NAMES},
        },
        "test": evaluation["test_metrics"],
        "test_ece": evaluation["test_ece"],
        "raw_test_ece": evaluation["raw_test_ece"],
        "calibration": calibration_info,
        "cv_summary": [
            {
                "model": row["model"],
                "oof_pr_auc": row["oof"]["pr_auc"],
                "oof_roc_auc": row["oof"]["roc_auc"],
                "oof_recall": row["oof"]["recall"],
                "oof_precision": row["oof"]["precision"],
                "oof_fbeta": row["oof"]["fbeta_score"],
                "oof_false_negatives": row["oof"]["false_negatives"],
                "fold_pr_auc_mean": row["fold_pr_auc_mean"],
                "fold_pr_auc_std": row["fold_pr_auc_std"],
            }
            for row in cv_results
        ],
        "selected_params": selected_params,
        "tuning": {
            name: {key: value for key, value in tuning_info[name].items() if key != "search_space"}
            for name in MODEL_NAMES
        },
        "shap": {
            "output_space": shap_summary["space"],
            "base_value": shap_summary["base_value"],
            "additivity_max_abs_error": shap_summary["additivity_max_abs_error"],
            "top_features": shap_summary["importance"][:5],
        },
        "library_versions": library_versions,
    }
    write_json(models_dir / "model_metadata.json", metadata)

    write_json(
        reports_dir / "model_comparison.json",
        {
            "generated_at": utc_now_iso(),
            "data_source": source,
            "seed": seed,
            "cv_folds": int(training_cfg["cv_folds"]),
            "recall_floor": recall_floor,
            "fbeta": fbeta,
            "tuning": {
                name: {key: value for key, value in tuning_info[name].items() if key != "search_space"}
                for name in MODEL_NAMES
            },
            "cv_results": cv_results,
            "validation_results": {
                name: {
                    "metrics": validation_results[name]["metrics"],
                    "threshold_meta": validation_results[name]["threshold_meta"],
                }
                for name in MODEL_NAMES
            },
            "selected_model": selected,
            "selection_reason": selection_reason,
            "selected_params": selected_params,
            "calibration": calibration_info,
            "locked_test_metrics": evaluation["test_metrics"],
        },
    )

    if source == "jpl_cad":
        data_note = (
            "Bulk source: NASA/JPL CNEOS close-approach data (CAD API: all Earth close approaches within "
            f"{cfg['dataset']['jpl_cad']['dist_max_au']} AU, {cfg['dataset']['jpl_cad']['date_min']} to {cfg['dataset']['jpl_cad']['date_max']}) "
            "joined with the JPL Small-Body Database NEO table for the PHA label (pha == 'Y'). Diameter range is estimated from H "
            "with the CNEOS albedo range 0.05-0.25. NeoWs feed/browse ingestion is implemented in `src/ingest_neows.py` and its "
            "cached responses live under `data/raw/neows/`."
        )
    else:
        data_note = "Source: NASA NeoWs API payloads cached under `data/raw/neows/`."

    report_context = {
        "generated_at": utc_now_iso(),
        "data_source": source,
        "data_note": data_note,
        "eda": eda,
        "split_manifest": split_manifest,
        "cv_folds": int(training_cfg["cv_folds"]),
        "recall_floor": recall_floor,
        "cv_results": cv_results,
        "validation_results": validation_results,
        "selected_model": selected,
        "selection_reason": selection_reason,
        "selected_params": selected_params,
        "calibration": calibration_info,
        "threshold_info": threshold_info,
        "test_metrics": evaluation["test_metrics"],
        "evaluation": evaluation,
        "false_negatives": fn_frame,
        "shap_importance": shap_summary["importance"],
        "shap_additivity_max_abs_error": shap_summary["additivity_max_abs_error"],
        "artifacts": [
            "configs/config.yaml",
            "data/processed/asteroid_features.parquet",
            "data/splits/train_ids.json",
            "data/splits/val_ids.json",
            "data/splits/test_ids.json",
            "data/splits/split_manifest.json",
            "models/best_model.joblib",
            "models/preprocessor.joblib",
            "models/calibrator.joblib",
            "models/threshold.json",
            "models/shap_explainer.joblib",
            "models/model_metadata.json",
            "outputs/figures/pr_curve.png",
            "outputs/figures/roc_curve.png",
            "outputs/figures/confusion_matrix.png",
            "outputs/figures/calibration_plot.png",
            "outputs/figures/shap_summary.png",
            "outputs/figures/shap_global_importance.png",
            "outputs/false_negative_audit.csv",
            "outputs/reports/model_comparison.json",
            "outputs/reports/evaluation_metrics.json",
            "outputs/reports/evaluation_report.md",
            "outputs/reports/shap_global_importance.json",
            "outputs/reports/shap_local_examples.json",
        ],
        "commands": [
            ". .venv\\Scripts\\Activate.ps1",
            "python -m src.ingest_neows jpl",
            "python -m src.features --source jpl_cad",
            "python -m src.split_data",
            "python -m src.train",
            "python -m src.evaluate",
            "python -m src.explain",
            "python -m pytest -q",
            "python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000",
        ],
    }
    report_path = ev.write_evaluation_report(reports_dir, report_context)
    log.info("Evaluation report written to %s", report_path)
    log.info(
        "DONE | selected=%s | tau*=%.6f | TEST Recall=%.4f F2=%.4f PR-AUC=%.4f Precision=%.4f FN=%d",
        selected, threshold, evaluation["test_metrics"]["recall"], evaluation["test_metrics"]["fbeta_score"],
        evaluation["test_metrics"]["pr_auc"], evaluation["test_metrics"]["precision"], evaluation["test_metrics"]["false_negatives"],
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.train", description="Train, select, calibrate and evaluate the hazard classifier")
    parser.add_argument("--config", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    return train_pipeline(cfg)


if __name__ == "__main__":
    sys.exit(main())
