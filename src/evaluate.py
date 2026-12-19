"""Recall-first evaluation: metrics, threshold tuning, calibration, plots, reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.frozen import FrozenEstimator  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402

from src.features import FEATURE_COLUMNS, build_physical_features  # noqa: E402
from src.utils import (  # noqa: E402
    config_paths,
    ensure_project_dirs,
    get_logger,
    load_config,
    read_json,
    utc_now_iso,
    write_json,
)

DPI = 300


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    threshold: float,
    fbeta: float = 2.0,
) -> dict[str, Any]:
    """Classification metrics at a fixed decision threshold (recall-first set)."""
    truth = np.asarray(y_true, dtype=int)
    prob = np.asarray(y_prob, dtype=float)
    pred = (prob >= float(threshold)).astype(int)
    tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
    recall = _safe_ratio(tp, tp + fn)
    precision = _safe_ratio(tp, tp + fp)
    beta2 = fbeta**2
    fbeta_score = _safe_ratio((1.0 + beta2) * precision * recall, beta2 * precision + recall)
    f1 = _safe_ratio(2.0 * precision * recall, precision + recall)
    has_both_classes = len(np.unique(truth)) == 2
    return {
        "threshold": float(threshold),
        "fbeta": float(fbeta),
        "recall": recall,
        "precision": precision,
        "f2": fbeta_score if abs(fbeta - 2.0) < 1e-9 else None,
        "fbeta_score": fbeta_score,
        "f1": f1,
        "accuracy": _safe_ratio(tp + tn, len(truth)),
        "pr_auc": float(average_precision_score(truth, prob)) if has_both_classes else float("nan"),
        "roc_auc": float(roc_auc_score(truth, prob)) if has_both_classes else float("nan"),
        "brier": float(np.mean((prob - truth) ** 2)),
        "false_negatives": int(fn),
        "false_positives": int(fp),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "false_negative_rate": _safe_ratio(fn, tp + fn),
        "false_positive_rate": _safe_ratio(fp, fp + tn),
        "support": int(len(truth)),
        "positives": int(truth.sum()),
        "positive_rate": _safe_ratio(truth.sum(), len(truth)),
    }


def expected_calibration_error(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    n_bins: int = 15,
) -> tuple[float, list[dict[str, Any]]]:
    """Equal-width ECE over [0, 1] and the per-bin reliability table."""
    truth = np.asarray(y_true, dtype=float)
    prob = np.asarray(y_prob, dtype=float)
    if len(truth) == 0:
        return float("nan"), []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_index = np.clip(np.digitize(prob, edges[1:-1], right=True), 0, n_bins - 1)
    table: list[dict[str, Any]] = []
    ece = 0.0
    n = len(truth)
    for bin_id in range(n_bins):
        mask = bin_index == bin_id
        count = int(mask.sum())
        if count == 0:
            continue
        mean_prob = float(prob[mask].mean())
        fraction_positive = float(truth[mask].mean())
        gap = abs(mean_prob - fraction_positive)
        ece += (count / n) * gap
        table.append(
            {
                "bin_lower": float(edges[bin_id]),
                "bin_upper": float(edges[bin_id + 1]),
                "count": count,
                "mean_predicted": mean_prob,
                "fraction_positive": fraction_positive,
                "gap": gap,
            }
        )
    return float(ece), table


def tune_threshold(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    *,
    recall_floor: float = 0.98,
    fbeta: float = 2.0,
) -> tuple[float, dict[str, Any]]:
    """Pick the F-beta optimal threshold subject to recall >= recall_floor.

    All distinct cut points of the predicted probabilities are scanned in O(n log n).
    When several thresholds tie on F-beta, the highest threshold wins (fewer
    false alarms). If the recall floor cannot be reached, the F-beta optimal
    threshold is returned with ``recall_floor_met=False``.
    """
    truth = np.asarray(y_true, dtype=int)
    prob = np.asarray(y_prob, dtype=float)
    positives = int(truth.sum())
    if len(truth) == 0 or positives == 0:
        return 0.5, {"recall_floor": float(recall_floor), "recall_floor_met": False, "note": "no positive labels"}

    order = np.argsort(-prob, kind="mergesort")
    sorted_prob = prob[order]
    sorted_true = truth[order]
    cumulative_tp = np.cumsum(sorted_true)
    cut_sizes = np.arange(1, len(sorted_true) + 1)
    # Keep only the last index of each tie group so that prob >= threshold selects exactly k rows.
    last_of_tie = np.ones(len(sorted_prob), dtype=bool)
    last_of_tie[:-1] = sorted_prob[:-1] != sorted_prob[1:]
    cumulative_tp = cumulative_tp[last_of_tie]
    cut_sizes = cut_sizes[last_of_tie]
    thresholds = sorted_prob[last_of_tie]

    recall = cumulative_tp / positives
    precision = cumulative_tp / cut_sizes
    beta2 = fbeta**2
    denominator = beta2 * precision + recall
    fbeta_scores = np.where(denominator > 0, (1.0 + beta2) * precision * recall / np.maximum(denominator, 1e-12), 0.0)

    feasible = recall >= recall_floor - 1e-12
    if feasible.any():
        candidate_idx = np.flatnonzero(feasible)
        best = int(candidate_idx[np.argmax(fbeta_scores[candidate_idx])])
        floor_met = True
    else:
        best = int(np.argmax(fbeta_scores))
        floor_met = False

    chosen = float(thresholds[best])
    meta = {
        "threshold": chosen,
        "recall_floor": float(recall_floor),
        "recall_floor_met": bool(floor_met),
        "fbeta": float(fbeta),
        "recall_at_threshold": float(recall[best]),
        "precision_at_threshold": float(precision[best]),
        "fbeta_at_threshold": float(fbeta_scores[best]),
        "n_candidates": int(len(thresholds)),
        "n_predicted_positive": int(cut_sizes[best]),
    }
    return chosen, meta


def fit_calibrator(prefit_estimator: Any, X_val: pd.DataFrame, y_val: np.ndarray, method: str = "isotonic") -> CalibratedClassifierCV:
    """Fit a probability calibrator on validation data around a frozen (already fitted) estimator.

    scikit-learn >= 1.6 freezes the base model with ``FrozenEstimator``; all rows
    passed to ``fit`` are then used only to fit the calibrator.
    """
    frozen = prefit_estimator if isinstance(prefit_estimator, FrozenEstimator) else FrozenEstimator(prefit_estimator)
    calibrator = CalibratedClassifierCV(estimator=frozen, method=method, cv=None)
    calibrator.fit(X_val, y_val)
    return calibrator


def evaluate_calibration(
    fitted_estimator: Any,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    *,
    method: str = "isotonic",
    n_bins: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare raw validation probabilities against K-fold out-of-sample calibration.

    Calibration quality for the decision uses 3-fold stratified out-of-fold
    predictions on the validation split (the calibrator never scores the rows
    it was fitted on). The returned calibrator is then refitted on all
    validation rows.
    """
    y_val = np.asarray(y_val, dtype=int)
    raw_val = np.asarray(fitted_estimator.predict_proba(X_val)[:, 1], dtype=float)
    raw_ece, _ = expected_calibration_error(y_val, raw_val, n_bins)
    raw_brier = float(np.mean((raw_val - y_val) ** 2))

    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof_calibrated = np.zeros(len(y_val), dtype=float)
    for fit_idx, held_idx in inner.split(X_val, y_val):
        fold_calibrator = fit_calibrator(fitted_estimator, X_val.iloc[fit_idx], y_val[fit_idx], method=method)
        oof_calibrated[held_idx] = fold_calibrator.predict_proba(X_val.iloc[held_idx])[:, 1]
    calibrated_oof_ece, _ = expected_calibration_error(y_val, oof_calibrated, n_bins)
    calibrated_oof_brier = float(np.mean((oof_calibrated - y_val) ** 2))

    final_calibrator = fit_calibrator(fitted_estimator, X_val, y_val, method=method)
    calibrated_val = np.asarray(final_calibrator.predict_proba(X_val)[:, 1], dtype=float)

    return {
        "method": method,
        "n_bins_ece": int(n_bins),
        "raw_val_ece": raw_ece,
        "raw_val_brier": raw_brier,
        "calibrated_oof_val_ece": calibrated_oof_ece,
        "calibrated_oof_val_brier": calibrated_oof_brier,
        "raw_val_probs": raw_val,
        "calibrated_oof_val_probs": oof_calibrated,
        "calibrated_val_probs": calibrated_val,
        "calibrator": final_calibrator,
    }


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------


def _save_figure(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_pr_curve(y_true: np.ndarray, y_prob: np.ndarray, metrics: dict[str, Any], path: Path, title: str) -> Path:
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.plot(recall, precision, color="#1f5fbf", linewidth=2, label=f"PR curve (PR-AUC = {metrics['pr_auc']:.4f})")
    ax.axhline(metrics["positive_rate"], color="#8a8f98", linestyle="--", linewidth=1, label=f"Base rate ({metrics['positive_rate']:.4f})")
    ax.scatter(
        [metrics["recall"]],
        [metrics["precision"]],
        color="#d1352b",
        zorder=5,
        s=55,
        label=f"Operating point tau*={metrics['threshold']:.4f}\nrecall={metrics['recall']:.3f}, precision={metrics['precision']:.3f}",
    )
    ax.set_xlabel("Recall (true positive rate)")
    ax.set_ylabel("Precision (positive predictive value)")
    ax.set_title(title)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    return _save_figure(fig, path)


def plot_roc_curve(y_true: np.ndarray, y_prob: np.ndarray, metrics: dict[str, Any], path: Path, title: str) -> Path:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.plot(fpr, tpr, color="#1f5fbf", linewidth=2, label=f"ROC curve (ROC-AUC = {metrics['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], color="#8a8f98", linestyle="--", linewidth=1, label="Chance")
    ax.scatter([metrics["false_positive_rate"]], [metrics["recall"]], color="#d1352b", zorder=5, s=55, label=f"Operating point tau*={metrics['threshold']:.4f}")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title(title)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    return _save_figure(fig, path)


def plot_confusion_matrix(metrics: dict[str, Any], path: Path, title: str) -> Path:
    matrix = np.array([[metrics["true_negatives"], metrics["false_positives"]], [metrics["false_negatives"], metrics["true_positives"]]])
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    labels = [["TN", "FP"], ["FN", "TP"]]
    for row in range(2):
        for col in range(2):
            value = matrix[row, col]
            color = "white" if value > matrix.max() * 0.55 else "black"
            ax.text(col, row, f"{labels[row][col]}\n{int(value):,}", ha="center", va="center", color=color, fontsize=13, fontweight="bold")
    ax.set_xticks([0, 1], ["Predicted benign", "Predicted hazardous"])
    ax.set_yticks([0, 1], ["Actual benign", "Actual hazardous"])
    ax.set_title(f"{title}\n(tau* = {metrics['threshold']:.4f})")
    return _save_figure(fig, path)


def plot_calibration(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    ece: float,
    brier: float,
    path: Path,
    title: str,
    n_bins: int = 15,
) -> Path:
    _, table = expected_calibration_error(y_true, y_prob, n_bins)
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    if table:
        mean_pred = [item["mean_predicted"] for item in table]
        observed = [item["fraction_positive"] for item in table]
        counts = [item["count"] for item in table]
        ax.bar(mean_pred, observed, width=0.045, color="#1f5fbf", alpha=0.45, label="Observed frequency per bin", edgecolor="#1f5fbf")
        ax.scatter(mean_pred, observed, color="#1f5fbf", s=[max(14, min(90, c / max(counts) * 90)) for c in counts], zorder=4)
    ax.plot([0, 1], [0, 1], color="#444444", linestyle="--", linewidth=1.2, label="Perfect calibration")
    ax.set_xlabel("Mean predicted hazard probability")
    ax.set_ylabel("Observed PHA fraction")
    ax.set_title(f"{title}\n(ECE = {ece:.4f}, Brier = {brier:.4f}, {n_bins} bins)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)
    return _save_figure(fig, path)


# --------------------------------------------------------------------------------------
# Locked hold-out evaluation
# --------------------------------------------------------------------------------------


def false_negative_frame(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    """Rows with a true PHA label that fall below the decision threshold."""
    truth = np.asarray(y_true, dtype=int)
    prob = np.asarray(y_prob, dtype=float)
    mask = (truth == 1) & (prob < float(threshold))
    columns = [
        "neo_reference_id",
        "name",
        "close_approach_date",
        "absolute_magnitude_h",
        "diam_mean_km",
        "diam_spread_km",
        "rel_velocity_kps",
        "miss_distance_au",
        "log_kinetic_energy_mt",
        "velocity_to_lunar_dist",
        "moid_au",
        "eccentricity",
        "inclination_deg",
    ]
    frame = df_test.loc[mask, [column for column in columns if column in df_test.columns]].copy()
    frame["hazard_probability"] = prob[mask]
    frame["threshold"] = float(threshold)
    if "data_source" in df_test.columns:
        frame["data_source"] = df_test.loc[mask, "data_source"].to_numpy()
    return frame.sort_values("hazard_probability", ascending=False).reset_index(drop=True)


def persist_evaluation_outputs(
    cfg: dict[str, Any],
    *,
    y_test: np.ndarray,
    probs_test: np.ndarray,
    raw_test: np.ndarray,
    threshold: float,
    model_name: str,
    evaluation: dict[str, Any],
    fn_frame: pd.DataFrame,
    log: Any = None,
) -> None:
    """Write hold-out figures, the false-negative audit and evaluation_metrics.json."""
    log = log or get_logger("evaluate")
    paths = config_paths(cfg)
    ensure_project_dirs(cfg)
    training_cfg = cfg["training"]
    fbeta = float(training_cfg["fbeta"])
    n_bins = int(training_cfg["calibration"]["n_bins_ece"])
    y_test = np.asarray(y_test, dtype=int)
    probs_test = np.asarray(probs_test, dtype=float)
    raw_test = np.asarray(raw_test, dtype=float)
    test_metrics = evaluation["test_metrics"]
    ece_test = float(evaluation["test_ece"])
    raw_metrics = compute_metrics(y_test, raw_test, threshold, fbeta)
    raw_ece, _ = expected_calibration_error(y_test, raw_test, n_bins)
    evaluation["raw_test_ece"] = float(raw_ece)
    evaluation["raw_test_metrics_at_same_threshold"] = raw_metrics

    figures_dir = paths["figures_dir"]
    plot_pr_curve(y_test, probs_test, test_metrics, figures_dir / "pr_curve.png", f"Hold-out PR curve - {model_name}")
    plot_roc_curve(y_test, probs_test, test_metrics, figures_dir / "roc_curve.png", f"Hold-out ROC curve - {model_name}")
    plot_confusion_matrix(test_metrics, figures_dir / "confusion_matrix.png", f"Hold-out confusion matrix - {model_name}")
    plot_calibration(y_test, probs_test, ece_test, test_metrics["brier"], figures_dir / "calibration_plot.png", f"Hold-out calibration - {model_name}", n_bins)

    fn_path = paths["false_negative_audit"]
    fn_frame.to_csv(fn_path, index=False)
    evaluation["false_negative_audit_path"] = str(fn_path)
    write_json(paths["reports_dir"] / "evaluation_metrics.json", evaluation)
    log.info(
        "HOLDOUT TEST @ tau*=%.6f | Recall=%.4f Precision=%.4f F2=%.4f PR-AUC=%.4f ROC-AUC=%.4f FN=%d FP=%d ECE=%.4f",
        threshold,
        test_metrics["recall"],
        test_metrics["precision"],
        test_metrics["f2"] if test_metrics["f2"] is not None else float("nan"),
        test_metrics["pr_auc"],
        test_metrics["roc_auc"],
        test_metrics["false_negatives"],
        test_metrics["false_positives"],
        ece_test,
    )


def run_final_evaluation(
    *,
    cfg: dict[str, Any],
    pipeline: Any,
    calibrator: Any,
    threshold: float,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    df_test: pd.DataFrame,
    probs_test: np.ndarray,
    model_name: str,
    calibrated: bool,
    calibration_info: dict[str, Any],
    write_outputs: bool = True,
    log: Any = None,
) -> dict[str, Any]:
    """Evaluate the locked model once on the untouched hold-out test split.

    With ``write_outputs=False`` the metrics are computed and returned without
    touching any saved report, figure or audit file (used by the v2 safety gate).
    """
    log = log or get_logger("evaluate")
    paths = config_paths(cfg)
    training_cfg = cfg["training"]
    fbeta = float(training_cfg["fbeta"])
    n_bins = int(training_cfg["calibration"]["n_bins_ece"])

    y_test = np.asarray(y_test, dtype=int)
    probs_test = np.asarray(probs_test, dtype=float)
    raw_test = np.asarray(pipeline.predict_proba(X_test)[:, 1], dtype=float)

    test_metrics = compute_metrics(y_test, probs_test, threshold, fbeta)
    raw_test_metrics = compute_metrics(y_test, raw_test, threshold, fbeta)
    ece_test, _ = expected_calibration_error(y_test, probs_test, n_bins)
    raw_ece_test, _ = expected_calibration_error(y_test, raw_test, n_bins)
    fn_frame = false_negative_frame(df_test, y_test, probs_test, threshold)

    evaluation = {
        "generated_at": utc_now_iso(),
        "model_name": model_name,
        "calibrated": bool(calibrated),
        "threshold": float(threshold),
        "test_metrics": test_metrics,
        "test_ece": ece_test,
        "raw_test_ece": raw_ece_test,
        "raw_test_metrics_at_same_threshold": raw_test_metrics,
        "n_test_rows": int(len(y_test)),
        "n_test_positives": int(y_test.sum()),
        "false_negative_count": int(test_metrics["false_negatives"]),
        "calibration": {key: value for key, value in calibration_info.items() if not isinstance(value, np.ndarray)},
        "false_negative_audit_path": str(paths["false_negative_audit"]),
    }
    if write_outputs:
        persist_evaluation_outputs(
            cfg,
            y_test=y_test,
            probs_test=probs_test,
            raw_test=raw_test,
            threshold=threshold,
            model_name=model_name,
            evaluation=evaluation,
            fn_frame=fn_frame,
            log=log,
        )
    return {"evaluation": evaluation, "false_negatives": fn_frame}


# --------------------------------------------------------------------------------------
# Markdown report
# --------------------------------------------------------------------------------------


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "n/a"
    return f"{number:.{digits}f}"


def write_evaluation_report(report_dir: Path, context: dict[str, Any]) -> Path:
    """Write the factual evaluation report from real executed results."""
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    add = lines.append

    test = context["test_metrics"]
    threshold_info = context["threshold_info"]
    calibration = context["calibration"]
    eda = context["eda"]
    split_manifest = context["split_manifest"]
    model_name = context["selected_model"]

    add("# Evaluation Report: Asteroid Threat Classifier")
    add("")
    add(f"Generated at: {context['generated_at']}")
    add("")
    add("All numbers in this report come from executed runs on real NASA data cached under `data/raw/`.")
    add("")
    add("## 1. Data and Provenance")
    add("")
    add(f"- Active training source: `{context['data_source']}`.")
    add(f"- {context['data_note']}")
    add(f"- Rows after validation: {eda['rows']:,} | unique asteroids (`neo_reference_id`): {eda['unique_asteroids']:,}")
    add(f"- PHA rows: {eda['pha_rows']:,} ({100.0 * (eda['positive_rate_rows'] or 0.0):.2f}%) | benign rows: {eda['benign_rows']:,} | imbalance ratio: {eda['imbalance_ratio_rows']}")
    add(f"- PHA asteroids: {eda['pha_asteroids']:,} of {eda['unique_asteroids']:,} ({100.0 * (eda['positive_rate_asteroids'] or 0.0):.2f}%)")
    add(f"- Close-approach dates: {eda['date_min']} to {eda['date_max']}")
    add(f"- Asteroids with 2 or more close approaches: {100.0 * (eda['repeat_asteroid_fraction'] or 0.0):.2f}% of asteroids; rows from repeat asteroids: {100.0 * (eda.get('rows_from_repeat_asteroids_fraction') or 0.0):.2f}%")
    add(f"- Raw rows read: {eda['validation']['input_rows']:,} | rejected by schema gate: {eda['validation']['rejected_rows']:,} | duplicates removed: {eda['validation']['duplicates_removed']:,}")
    add("")

    add("## 2. Splits (grouped by asteroid ID, stratified)")
    add("")
    add(f"Seed: {split_manifest['seed']} | Method: `{split_manifest['method']}` | Zero `neo_reference_id` overlap asserted.")
    add("")
    add("| Split | Rows | Asteroids | PHA rows | PHA rate | PHA asteroids |")
    add("| :--- | ---: | ---: | ---: | ---: | ---: |")
    for name in ("train", "val", "test"):
        summary = split_manifest["splits"][name]
        add(f"| {name} | {summary['rows']:,} | {summary['asteroids']:,} | {summary['pha_rows']:,} | {100.0 * (summary['positive_rate_rows'] or 0.0):.2f}% | {summary['pha_asteroids']:,} |")
    add("")

    add("## 3. Cross-Validation on the Train Split (StratifiedGroupKFold)")
    add("")
    add(f"Folds: {context['cv_folds']} | Groups: `neo_reference_id` | OOF threshold tuned with recall floor {context['recall_floor']:.2f}.")
    add("")
    add("| Model | Tuned | OOF PR-AUC | OOF ROC-AUC | Fold PR-AUC (mean +/- std) | OOF Recall | OOF Precision | OOF F2 | OOF FN |")
    add("| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |")
    for row in context["cv_results"]:
        oof = row["oof"]
        add(
            f"| {row['model']} | {'yes' if row['tuning']['tuned'] else 'no'} | {_fmt(oof['pr_auc'])} | {_fmt(oof['roc_auc'])} | "
            f"{_fmt(row['fold_pr_auc_mean'])} +/- {_fmt(row['fold_pr_auc_std'])} | {_fmt(oof['recall'])} | {_fmt(oof['precision'])} | "
            f"{_fmt(oof['fbeta_score'])} | {oof['false_negatives']} |"
        )
    add("")

    add("## 4. Validation Tuning and Model Selection")
    add("")
    add("Each model is fitted on the train split only. Its threshold is tuned on the validation split: maximize F2 subject to recall >= the floor.")
    add("")
    add("| Model | Val PR-AUC | Val ROC-AUC | Val threshold | Val Recall | Val Precision | Val F2 | Val FN | Val FP | Recall floor met |")
    add("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for name, row in context["validation_results"].items():
        m = row["metrics"]
        add(
            f"| {name} | {_fmt(m['pr_auc'])} | {_fmt(m['roc_auc'])} | {_fmt(m['threshold'], 6)} | {_fmt(m['recall'])} | {_fmt(m['precision'])} | "
            f"{_fmt(m['fbeta_score'])} | {m['false_negatives']} | {m['false_positives']} | {'yes' if row['threshold_meta']['recall_floor_met'] else 'no'} |"
        )
    add("")
    add(f"Selected model: **{model_name}**. {context['selection_reason']}")
    add("")
    add("Tuned hyper-parameters:")
    add("")
    add("```json")
    add(json.dumps(context["selected_params"], indent=2))
    add("```")
    add("")

    add("## 5. Probability Calibration")
    add("")
    add(f"- Method attempted: `{calibration['method']}` fitted on the validation split around the frozen base model.")
    add(f"- Validation raw: ECE = {_fmt(calibration['val']['raw_ece'])}, Brier = {_fmt(calibration['val']['raw_brier'])}")
    add(f"- Validation calibrated (3-fold out-of-fold on validation): ECE = {_fmt(calibration['val']['calibrated_oof_ece'])}, Brier = {_fmt(calibration['val']['calibrated_oof_brier'])}")
    add(f"- Calibration applied: **{'yes' if calibration['applied'] else 'no'}**. Reason: {calibration['reason']}")
    add(f"- Hold-out test ECE: {_fmt(context['evaluation']['test_ece'])} (raw model output at the same threshold: {_fmt(context['evaluation']['raw_test_ece'])})")
    add(f"- Hold-out test Brier: {_fmt(test['brier'])} (raw model output: {_fmt(context['evaluation']['raw_test_metrics_at_same_threshold']['brier'])})")
    add("")

    add("## 6. Locked Hold-Out Test Evaluation (single run)")
    add("")
    add(f"Decision threshold tau* = **{_fmt(threshold_info['threshold'], 6)}** (tuned on validation only) | watchlist tier boundary = {_fmt(threshold_info['watchlist_threshold'], 6)}")
    add("")
    add("| Metric | Value |")
    add("| :--- | ---: |")
    add(f"| Recall (primary) | {_fmt(test['recall'])} |")
    add(f"| F2-score | {_fmt(test['fbeta_score'])} |")
    add(f"| PR-AUC | {_fmt(test['pr_auc'])} |")
    add(f"| ROC-AUC | {_fmt(test['roc_auc'])} |")
    add(f"| Precision | {_fmt(test['precision'])} |")
    add(f"| Brier score | {_fmt(test['brier'])} |")
    add(f"| False negatives | {test['false_negatives']} of {test['positives']} PHA rows |")
    add(f"| False positives | {test['false_positives']} of {test['true_negatives'] + test['false_positives']} benign rows |")
    add(f"| True positives / True negatives | {test['true_positives']} / {test['true_negatives']} |")
    add(f"| Test rows / PHA rows | {test['support']} / {test['positives']} |")
    add("")
    add("Confusion matrix (rows = actual, columns = predicted):")
    add("")
    add("| | Predicted benign | Predicted hazardous |")
    add("| :--- | ---: | ---: |")
    add(f"| Actual benign | {test['true_negatives']} | {test['false_positives']} |")
    add(f"| Actual PHA | {test['false_negatives']} | {test['true_positives']} |")
    add("")

    add("## 7. False-Negative Error Analysis")
    add("")
    fn_frame: pd.DataFrame = context["false_negatives"]
    add(f"False negatives on the hold-out test set: **{len(fn_frame)}**. The complete list is in `outputs/false_negative_audit.csv`.")
    add("")
    if len(fn_frame) > 0:
        add("| Asteroid | Date | H | Mean diameter (km) | v_rel (km/s) | Miss distance (AU) | Hazard probability |")
        add("| :--- | :--- | ---: | ---: | ---: | ---: | ---: |")
        for _, row in fn_frame.head(25).iterrows():
            add(
                f"| {row['neo_reference_id']} | {row['close_approach_date']} | {_fmt(row['absolute_magnitude_h'], 2)} | {_fmt(row['diam_mean_km'], 4)} | "
                f"{_fmt(row['rel_velocity_kps'], 2)} | {_fmt(row['miss_distance_au'], 5)} | {_fmt(row['hazard_probability'], 4)} |"
            )
        add("")
        add(
            "Reading the table: a missed PHA is usually an asteroid whose close-approach geometry and "
            "orbital elements look benign (large miss distance, small estimated diameter, slow relative "
            "velocity, low eccentricity or high inclination). The v2 model sees JPL SBDB MOID, eccentricity, "
            "perihelion distance and inclination, which reduces but does not remove these misses."
        )
    else:
        add("No PHA row on the hold-out test set fell below the threshold.")
    add("")

    add("## 8. SHAP Global Importance")
    add("")
    add("Mean absolute TreeSHAP value (log-odds scale) on the hold-out test rows:")
    add("")
    add("| Rank | Feature | Mean absolute SHAP | Mean signed SHAP |")
    add("| ---: | :--- | ---: | ---: |")
    for rank, item in enumerate(context["shap_importance"], start=1):
        add(f"| {rank} | {item['feature']} | {_fmt(item['mean_abs_shap'])} | {_fmt(item['mean_signed_shap'])} |")
    add("")
    add("SHAP additivity check on test rows: max |sigmoid(base + sum(SHAP)) - model probability| = " f"{_fmt(context['shap_additivity_max_abs_error'], 6)}")
    add("")

    add("## 9. Artifacts")
    add("")
    for artifact in context["artifacts"]:
        add(f"- `{artifact}`")
    add("")

    add("## 10. Reproduce")
    add("")
    add("```powershell")
    for command in context["commands"]:
        add(command)
    add("```")
    add("")
    add("The hold-out test split was used once, after model selection, calibration and threshold tuning were frozen.")
    add("")

    path = report_dir / "evaluation_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# --------------------------------------------------------------------------------------
# Standalone re-evaluation from saved artifacts
# --------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.evaluate", description="Re-run the locked hold-out evaluation from saved artifacts")
    parser.add_argument("--config", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    paths = ensure_project_dirs(cfg)
    log = get_logger("evaluate")

    from src.split_data import load_splits

    dataset_path = paths["processed_dataset"]
    if not dataset_path.exists():
        log.error("Processed dataset missing. Run the feature pipeline first.")
        return 2
    dataset = pd.read_parquet(dataset_path)
    row_splits, _ = load_splits(dataset, paths["splits_dir"], cfg["split"]["group_column"])
    test_rows = row_splits["test"]
    df_test = dataset.iloc[test_rows].reset_index(drop=True)
    y_test = df_test["is_hazardous"].to_numpy(dtype=int)

    models_dir = paths["models_dir"]
    pipeline = joblib.load(models_dir / "best_model.joblib")
    calibrator = joblib.load(models_dir / "calibrator.joblib")
    threshold_info = read_json(models_dir / "threshold.json")
    metadata = read_json(models_dir / "model_metadata.json") or {}
    if threshold_info is None or metadata.get("model_name") is None:
        log.error("Model artifacts are incomplete. Run `python -m src.train` first.")
        return 2
    features = list(threshold_info.get("features") or FEATURE_COLUMNS)
    orbital_defaults = threshold_info.get("orbital_defaults") or {}
    X_test = build_physical_features(df_test, cfg.get("physics"), orbital_defaults)[features]

    probs_raw = pipeline.predict_proba(X_test)[:, 1]
    probs = calibrator.predict_proba(X_test)[:, 1] if calibrator is not None else probs_raw
    result = run_final_evaluation(
        cfg=cfg,
        pipeline=pipeline,
        calibrator=calibrator,
        threshold=float(threshold_info["threshold"]),
        X_test=X_test,
        y_test=y_test,
        df_test=df_test,
        probs_test=probs,
        model_name=threshold_info["model_name"],
        calibrated=bool(threshold_info["calibrated"]),
        calibration_info=metadata.get("calibration", {"method": "none", "applied": False, "val": {}, "reason": "n/a"}),
        log=log,
    )
    print(json.dumps(result["evaluation"]["test_metrics"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
