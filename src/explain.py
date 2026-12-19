"""TreeSHAP explainability: global importance, local attributions and artifacts."""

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
import shap  # noqa: E402

from src.features import FEATURE_COLUMNS  # noqa: E402
from src.utils import config_paths, ensure_project_dirs, get_logger, load_config, read_json, write_json  # noqa: E402

TREE_MODEL_CLASSES = {
    "LGBMClassifier",
    "XGBClassifier",
    "RandomForestClassifier",
    "ExtraTreesClassifier",
    "DecisionTreeClassifier",
    "GradientBoostingClassifier",
    "HistGradientBoostingClassifier",
}


def build_explainer(pipeline: Any, X_background: pd.DataFrame | None = None) -> Any:
    """Create a TreeExplainer for tree classifiers (LinearExplainer as a fallback)."""
    classifier = pipeline.named_steps["classifier"]
    class_name = type(classifier).__name__
    if class_name in TREE_MODEL_CLASSES:
        return shap.TreeExplainer(classifier, feature_perturbation="tree_path_dependent")
    if X_background is None:
        raise ValueError("X_background is required for non-tree explainers")
    transformed = _transform(pipeline, X_background)
    return shap.LinearExplainer(classifier, transformed)


def _transform(pipeline: Any, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    preprocessor = pipeline.named_steps["preprocess"]
    transformed = preprocessor.transform(X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    return np.asarray(transformed, dtype=float)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -60.0, 60.0)))


def positive_shap_values(explainer: Any, transformed: np.ndarray) -> np.ndarray:
    """Return SHAP values for the positive (hazardous) class as shape (n_rows, n_features)."""
    values = explainer.shap_values(transformed)
    if hasattr(values, "values"):
        values = values.values
    if isinstance(values, list):
        values = values[-1] if len(values) >= 2 else values[0]
    array = np.asarray(values, dtype=float)
    if array.ndim == 3:
        array = array[:, :, -1]
    if array.ndim == 1:
        array = array.reshape(1, -1)
    return array


def _expected_value_candidates(explainer: Any) -> list[float]:
    base = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    return [float(item) for item in base]


def build_explainer_bundle(
    pipeline: Any, X_background: pd.DataFrame, feature_columns: list[str] | None = None
) -> dict[str, Any]:
    """Fit the explainer and resolve the positive-class base value and output space.

    The base value and space (log-odds or probability) are verified against the
    model's own ``predict_proba`` through the SHAP additivity identity.
    """
    classifier = pipeline.named_steps["classifier"]
    transformed = _transform(pipeline, X_background)
    explainer = build_explainer(pipeline, X_background)
    shap_values = positive_shap_values(explainer, transformed)
    summed = shap_values.sum(axis=1)
    model_proba = np.asarray(classifier.predict_proba(transformed)[:, 1], dtype=float)

    best: dict[str, Any] | None = None
    for base in _expected_value_candidates(explainer):
        for space in ("log_odds", "probability"):
            reconstructed = _sigmoid(base + summed) if space == "log_odds" else np.clip(base + summed, 0.0, 1.0)
            error = float(np.max(np.abs(reconstructed - model_proba)))
            if best is None or error < best["additivity_max_abs_error"]:
                best = {"base_value": base, "space": space, "additivity_max_abs_error": error}
    assert best is not None
    return {
        "explainer": explainer,
        "base_value": float(best["base_value"]),
        "space": str(best["space"]),
        "additivity_max_abs_error": float(best["additivity_max_abs_error"]),
        "features": list(feature_columns or X_background.columns),
        "model_name": type(classifier).__name__,
        "feature_perturbation": "tree_path_dependent" if type(classifier).__name__ in TREE_MODEL_CLASSES else "linear",
        "n_background_rows": int(len(X_background)),
    }


def local_contributions(bundle: dict[str, Any], pipeline: Any, X: pd.DataFrame, top_n: int = 3) -> list[dict[str, Any]]:
    """Per-asteroid SHAP attributions sorted by absolute impact."""
    bundle_explainer = bundle["explainer"]
    features = list(bundle.get("features") or FEATURE_COLUMNS)
    transformed = _transform(pipeline, X[features])
    shap_values = positive_shap_values(bundle_explainer, transformed)
    space = bundle.get("space", "log_odds")
    unit = "log-odds" if space == "log_odds" else "probability"
    rows: list[dict[str, Any]] = []
    for row_index in range(len(X)):
        values = shap_values[row_index]
        contributions = []
        for feature_index, feature in enumerate(features):
            value = float(values[feature_index])
            contributions.append(
                {
                    "feature": feature,
                    "feature_value": float(np.asarray(X[feature].iloc[row_index], dtype=float)),
                    "shap_value": value,
                    "impact": f"{value:+.3f} {unit}",
                    "direction": "increases_risk" if value >= 0 else "decreases_risk",
                }
            )
        contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
        rows.append(
            {
                "base_value": float(bundle["base_value"]),
                "space": space,
                "contributions": contributions,
                "top_drivers": contributions[: max(1, int(top_n))],
            }
        )
    return rows


def run_explainability(
    cfg: dict[str, Any],
    pipeline: Any,
    X_background: pd.DataFrame,
    *,
    y_background: np.ndarray | None = None,
    probs_background: np.ndarray | None = None,
    feature_columns: list[str] | None = None,
    log: Any = None,
) -> dict[str, Any]:
    """Compute global + local TreeSHAP explanations, save artifacts and figures."""
    log = log or get_logger("explain")
    paths = ensure_project_dirs(cfg)
    figures_dir = paths["figures_dir"]
    reports_dir = paths["reports_dir"]
    models_dir = paths["models_dir"]

    features = list(feature_columns or FEATURE_COLUMNS)
    X_bg = X_background[features].reset_index(drop=True)
    bundle = build_explainer_bundle(pipeline, X_bg, feature_columns=features)
    joblib.dump(bundle, models_dir / "shap_explainer.joblib")

    transformed = _transform(pipeline, X_bg)
    shap_values = positive_shap_values(bundle["explainer"], transformed)
    abs_mean = np.abs(shap_values).mean(axis=0)
    signed_mean = shap_values.mean(axis=0)
    importance_df = pd.DataFrame(
        {"feature": features, "mean_abs_shap": abs_mean, "mean_signed_shap": signed_mean}
    ).sort_values("mean_abs_shap", ascending=False, kind="mergesort")
    importance_df.insert(0, "rank", np.arange(1, len(importance_df) + 1))
    importance = importance_df.to_dict(orient="records")

    unit = "log-odds" if bundle["space"] == "log_odds" else "probability"
    write_json(
        reports_dir / "shap_global_importance.json",
        {
            "model_name": bundle["model_name"],
            "output_space": bundle["space"],
            "output_unit": unit,
            "base_value": bundle["base_value"],
            "n_rows": int(len(X_bg)),
            "additivity_max_abs_error": bundle["additivity_max_abs_error"],
            "importance": importance,
        },
    )

    # Global beeswarm summary plot.
    plt.figure(figsize=(8.2, 5.6))
    shap.summary_plot(shap_values, X_bg, feature_names=features, show=False, plot_size=None)
    plt.title(f"TreeSHAP summary - {bundle['model_name']} (hold-out test rows, n={len(X_bg)})")
    plt.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(figures_dir / "shap_summary.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close("all")

    # Global bar plot of mean absolute SHAP.
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ordered = importance_df.iloc[::-1]
    colors = ["#d1352b" if value > 0 else "#1f5fbf" for value in ordered["mean_signed_shap"]]
    ax.barh(ordered["feature"], ordered["mean_abs_shap"], color=colors, alpha=0.9)
    ax.set_xlabel(f"Mean |SHAP value| ({unit})")
    ax.set_title(f"Global feature importance - {bundle['model_name']}\n(bar color: mean signed SHAP, red = raises risk)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "shap_global_importance.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # A few per-asteroid examples for the report and for parity checks with /explain.
    local_examples: list[dict[str, Any]] = []
    if y_background is not None and probs_background is not None:
        probabilities = np.asarray(probs_background, dtype=float)
        labels = np.asarray(y_background, dtype=int)
        local = local_contributions(bundle, pipeline, X_bg, top_n=5)
        positive_idx = np.flatnonzero(labels == 1)
        negative_idx = np.flatnonzero(labels == 0)
        picks: list[tuple[str, int]] = []
        if len(positive_idx):
            best_pos = positive_idx[np.argmax(probabilities[positive_idx])]
            worst_pos = positive_idx[np.argmin(probabilities[positive_idx])]
            picks.append(("highest_probability_pha", int(best_pos)))
            if int(worst_pos) != int(best_pos):
                picks.append(("lowest_probability_pha", int(worst_pos)))
        if len(negative_idx):
            highest_neg = negative_idx[np.argmax(probabilities[negative_idx])]
            picks.append(("highest_probability_benign", int(highest_neg)))
        for label, idx in picks:
            local_examples.append(
                {
                    "case": label,
                    "row_index": idx,
                    "true_label": int(labels[idx]),
                    "hazard_probability": float(probabilities[idx]),
                    "base_value": local[idx]["base_value"],
                    "space": local[idx]["space"],
                    "top_drivers": local[idx]["top_drivers"],
                }
            )
        write_json(reports_dir / "shap_local_examples.json", {"examples": local_examples})

    log.info(
        "SHAP explainability saved | space=%s base=%.4f additivity_max_abs_error=%.6f | top: %s",
        bundle["space"],
        bundle["base_value"],
        bundle["additivity_max_abs_error"],
        ", ".join(f"{item['feature']} ({item['mean_abs_shap']:.3f})" for item in importance[:3]),
    )
    return {
        "importance": importance,
        "space": bundle["space"],
        "base_value": bundle["base_value"],
        "additivity_max_abs_error": bundle["additivity_max_abs_error"],
        "top_drivers": importance[:5],
        "figures": [str(figures_dir / "shap_summary.png"), str(figures_dir / "shap_global_importance.png")],
        "local_examples": local_examples,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.explain", description="Recompute SHAP explanations from saved artifacts")
    parser.add_argument("--config", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    from src.features import build_physical_features
    from src.split_data import load_splits

    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    paths = ensure_project_dirs(cfg)
    log = get_logger("explain")
    dataset_path = paths["processed_dataset"]
    if not dataset_path.exists():
        log.error("Processed dataset missing. Run the feature pipeline first.")
        return 2
    dataset = pd.read_parquet(dataset_path)
    row_splits, _ = load_splits(dataset, paths["splits_dir"], cfg["split"]["group_column"])
    df_test = dataset.iloc[row_splits["test"]].reset_index(drop=True)
    pipeline = joblib.load(paths["models_dir"] / "best_model.joblib")
    calibrator = joblib.load(paths["models_dir"] / "calibrator.joblib")
    threshold_info = read_json(paths["models_dir"] / "threshold.json") or {}
    features = list(threshold_info.get("features") or FEATURE_COLUMNS)
    orbital_defaults = threshold_info.get("orbital_defaults") or {}
    X_test = build_physical_features(df_test, cfg.get("physics"), orbital_defaults)[features]
    y_test = df_test["is_hazardous"].to_numpy(dtype=int)
    probs = pipeline.predict_proba(X_test)[:, 1]
    if calibrator is not None:
        probs = calibrator.predict_proba(X_test)[:, 1]
    summary = run_explainability(
        cfg, pipeline, X_test, y_background=y_test, probs_background=probs, feature_columns=features, log=log
    )
    print(json.dumps({"space": summary["space"], "additivity_max_abs_error": summary["additivity_max_abs_error"], "top_drivers": summary["top_drivers"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
