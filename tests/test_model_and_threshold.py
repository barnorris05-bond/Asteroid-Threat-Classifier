"""Threshold tuning, metric math, artifact integrity and deterministic inference tests."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src import evaluate as ev
from src.features import FEATURE_COLUMNS, build_physical_features, telemetry_to_raw_row
from src.utils import load_config, read_json


# --------------------------------------------------------------------------------------
# Pure metric and threshold logic
# --------------------------------------------------------------------------------------


def test_tune_threshold_enforces_recall_floor_and_prefers_highest_threshold_on_ties():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    prob = np.array([0.9, 0.8, 0.4, 0.3, 0.7, 0.2, 0.1, 0.05])
    threshold, meta = ev.tune_threshold(y, prob, recall_floor=0.98, fbeta=2.0)
    assert meta["recall_floor_met"] is True
    assert threshold == pytest.approx(0.3)
    assert meta["recall_at_threshold"] >= 0.98
    metrics = ev.compute_metrics(y, prob, threshold, 2.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["false_negatives"] == 0
    assert metrics["precision"] == pytest.approx(0.8)
    assert metrics["fbeta_score"] == pytest.approx(5 * 0.8 * 1.0 / (4 * 0.8 + 1.0))


def test_tune_threshold_keeps_tied_probabilities_together():
    y = np.array([1, 1, 0, 0])
    prob = np.array([0.8, 0.8, 0.3, 0.1])
    threshold, meta = ev.tune_threshold(y, prob, recall_floor=0.98)
    assert threshold == pytest.approx(0.8)
    assert meta["n_predicted_positive"] == 2
    metrics = ev.compute_metrics(y, prob, threshold, 2.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)


def test_tune_threshold_handles_no_positive_labels():
    threshold, meta = ev.tune_threshold(np.zeros(5, dtype=int), np.linspace(0.1, 0.9, 5), recall_floor=0.98)
    assert threshold == 0.5
    assert meta["recall_floor_met"] is False


def test_tune_threshold_floor_changes_the_operating_point():
    # 8 high-confidence positives, 30 mid-probability negatives, 2 hard positives.
    prob = np.concatenate([np.full(8, 0.9), np.linspace(0.85, 0.5, 30), np.array([0.2, 0.1])])
    y = np.array([1] * 8 + [0] * 30 + [1, 1])

    strict_threshold, strict_meta = ev.tune_threshold(y, prob, recall_floor=0.98, fbeta=2.0)
    assert strict_meta["recall_floor_met"] is True
    assert strict_threshold == pytest.approx(0.1)
    assert strict_meta["recall_at_threshold"] == pytest.approx(1.0)
    assert strict_meta["precision_at_threshold"] == pytest.approx(10 / 40)

    relaxed_threshold, relaxed_meta = ev.tune_threshold(y, prob, recall_floor=0.70, fbeta=2.0)
    assert relaxed_meta["recall_floor_met"] is True
    assert relaxed_threshold == pytest.approx(0.9)
    assert relaxed_meta["recall_at_threshold"] == pytest.approx(0.8)
    assert relaxed_meta["precision_at_threshold"] == pytest.approx(1.0)
    assert relaxed_threshold > strict_threshold


def test_compute_metrics_hand_example():
    y = np.array([1, 1, 0, 0])
    prob = np.array([0.9, 0.4, 0.3, 0.1])
    metrics = ev.compute_metrics(y, prob, threshold=0.5, fbeta=2.0)
    assert metrics["true_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["true_negatives"] == 2
    assert metrics["false_positives"] == 0
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["f2"] == pytest.approx(5 * 1.0 * 0.5 / (4 * 1.0 + 0.5))
    assert metrics["f1"] == pytest.approx(2 * 1.0 * 0.5 / 1.5)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["brier"] == pytest.approx((0.01 + 0.36 + 0.09 + 0.01) / 4)
    assert metrics["false_negative_rate"] == pytest.approx(0.5)
    assert metrics["false_positive_rate"] == pytest.approx(0.0)


def test_expected_calibration_error_perfect_and_overconfident():
    ece, table = ev.expected_calibration_error(np.array([1, 0, 1, 0]), np.array([1.0, 0.0, 1.0, 0.0]), n_bins=5)
    assert ece == pytest.approx(0.0)
    assert sum(item["count"] for item in table) == 4
    ece_over, _ = ev.expected_calibration_error(np.array([0, 0]), np.array([0.9, 0.9]), n_bins=10)
    assert ece_over == pytest.approx(0.9)


def test_scale_pos_weight_is_computed_from_fold_labels():
    from src.train import scale_pos_weight_value

    assert scale_pos_weight_value(np.array([0, 0, 0, 1])) == pytest.approx(3.0)
    assert scale_pos_weight_value(np.array([1, 1])) == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# Saved artifacts
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def artifacts(project_root: Path) -> dict:
    models_dir = project_root / "models"
    required = ["best_model.joblib", "preprocessor.joblib", "calibrator.joblib", "threshold.json", "shap_explainer.joblib", "model_metadata.json"]
    missing = [name for name in required if not (models_dir / name).exists()]
    if missing:
        pytest.skip(f"Model artifacts missing ({missing}); run `python -m src.train` first")
    return {
        "pipeline": joblib.load(models_dir / "best_model.joblib"),
        "preprocessor": joblib.load(models_dir / "preprocessor.joblib"),
        "calibrator": joblib.load(models_dir / "calibrator.joblib"),
        "explainer": joblib.load(models_dir / "shap_explainer.joblib"),
        "threshold": read_json(models_dir / "threshold.json"),
        "metadata": read_json(models_dir / "model_metadata.json"),
    }


def test_model_artifacts_load_and_are_consistent(artifacts: dict):
    pipeline = artifacts["pipeline"]
    assert hasattr(pipeline, "named_steps")
    assert "preprocess" in pipeline.named_steps and "classifier" in pipeline.named_steps
    assert type(artifacts["preprocessor"]).__name__ == type(pipeline.named_steps["preprocess"]).__name__

    threshold_info = artifacts["threshold"]
    metadata = artifacts["metadata"]
    assert threshold_info["threshold"] == pytest.approx(metadata["threshold"])
    assert threshold_info["watchlist_threshold"] == pytest.approx(metadata["watchlist_threshold"])
    assert threshold_info["model_name"] == metadata["model_name"]
    assert bool(threshold_info["calibrated"]) is (artifacts["calibrator"] is not None)
    assert bool(metadata["calibrated"]) is (artifacts["calibrator"] is not None)
    assert threshold_info["features"] == FEATURE_COLUMNS
    assert metadata["features"] == FEATURE_COLUMNS
    assert 0.0 < threshold_info["threshold"] < 1.0
    assert 0.0 < threshold_info["watchlist_threshold"] < threshold_info["threshold"]
    assert threshold_info["recall_floor"] == pytest.approx(0.98)
    assert threshold_info["threshold_meta"]["recall_floor_met"] is True
    assert threshold_info["tuned_on"] == "validation split only"

    explainer = artifacts["explainer"]
    assert {"explainer", "base_value", "space", "additivity_max_abs_error", "features"} <= set(explainer)
    assert explainer["features"] == FEATURE_COLUMNS
    assert explainer["space"] in {"log_odds", "probability"}
    assert explainer["additivity_max_abs_error"] < 1e-6


def test_no_identifier_or_oracle_columns_in_feature_list(artifacts: dict):
    features = artifacts["threshold"]["features"]
    forbidden = {"neo_reference_id", "name", "close_approach_date", "is_hazardous", "pha", "is_sentry_object", "sentry_data"}
    assert forbidden.isdisjoint(set(features))
    assert len(features) == len(set(features)) == len(FEATURE_COLUMNS) == 18
    # v2 orbital elements are modeled inputs; their medians are saved for optional imputation.
    for orbital in ("moid_au", "log_moid_au", "eccentricity", "inclination_deg", "perihelion_au", "semi_major_axis_au", "aphelion_au", "orbital_period_y"):
        assert orbital in features
    defaults = artifacts["threshold"]["orbital_defaults"]
    assert set(defaults) == {"moid_au", "eccentricity", "perihelion_au", "inclination_deg"}
    assert all(np.isfinite(float(value)) for value in defaults.values())
    assert all(float(value) > 0 for value in defaults.values())
    assert artifacts["explainer"]["features"] == features


def test_recall_guardrails_hold_on_validation_and_holdout(artifacts: dict):
    metadata = artifacts["metadata"]
    threshold_meta = artifacts["threshold"]["threshold_meta"]
    validation = metadata["validation"]
    test = metadata["test"]
    circuit_breaker = metadata["circuit_breaker_recall"]
    assert threshold_meta["recall_at_threshold"] >= threshold_meta["recall_floor"] - 1e-9
    assert validation["final_metrics"]["recall"] >= circuit_breaker
    assert validation["final_metrics"]["recall"] >= threshold_meta["recall_floor"] - 1e-9
    assert test["recall"] >= circuit_breaker  # hold-out recall stays above the circuit breaker floor
    assert test["threshold"] == pytest.approx(metadata["threshold"])
    assert test["false_negatives"] == test["positives"] - test["true_positives"]
    assert test["false_positives"] == test["support"] - test["positives"] - test["true_negatives"]
    assert test["pr_auc"] > 0.5
    assert test["support"] == metadata["splits"]["test"]["rows"]
    assert test["positives"] == metadata["splits"]["test"]["pha_rows"]


def test_saved_outputs_match_model_metadata(project_root: Path, artifacts: dict):
    reports_dir = project_root / "outputs" / "reports"
    evaluation = read_json(reports_dir / "evaluation_metrics.json")
    assert evaluation is not None
    metadata = artifacts["metadata"]
    for key in ("recall", "precision", "pr_auc", "roc_auc", "false_negatives", "threshold"):
        assert evaluation["test_metrics"][key] == pytest.approx(metadata["test"][key])
    comparison = read_json(reports_dir / "model_comparison.json")
    assert comparison is not None
    assert comparison["selected_model"] == metadata["model_name"]
    assert {row["model"] for row in comparison["cv_results"]} == {
        "logistic_regression",
        "random_forest",
        "xgboost",
        "lightgbm",
    }
    for name in ("pr_curve.png", "roc_curve.png", "confusion_matrix.png", "calibration_plot.png", "shap_summary.png"):
        assert (project_root / "outputs" / "figures" / name).exists()
    assert (project_root / "outputs" / "false_negative_audit.csv").exists()
    assert (reports_dir / "evaluation_report.md").exists()


def test_deterministic_inference_and_preprocessor_parity(artifacts: dict):
    pipeline = artifacts["pipeline"]
    calibrator = artifacts["calibrator"]
    payload = dict(absolute_magnitude_h=20.4, diameter_mean_m=280.0, rel_vel_kps=18.5, miss_dist_au=0.032)

    cfg = load_config()
    orbital_defaults = artifacts["threshold"].get("orbital_defaults", {})

    def features() -> pd.DataFrame:
        raw = telemetry_to_raw_row(**payload, physics=cfg["physics"])
        return build_physical_features(raw, cfg["physics"], orbital_defaults)[FEATURE_COLUMNS]

    X_first, X_second = features(), features()
    np.testing.assert_array_equal(X_first.to_numpy(), X_second.to_numpy())
    assert list(X_first.columns) == artifacts["threshold"]["features"]

    prob_first = pipeline.predict_proba(X_first)[:, 1]
    prob_second = pipeline.predict_proba(X_second)[:, 1]
    np.testing.assert_allclose(prob_first, prob_second, rtol=0, atol=0)
    if calibrator is not None:
        calibrated_first = calibrator.predict_proba(X_first)[:, 1]
        calibrated_second = calibrator.predict_proba(X_second)[:, 1]
        np.testing.assert_allclose(calibrated_first, calibrated_second, rtol=0, atol=0)

    transformed_pipeline = pipeline.named_steps["preprocess"].transform(X_first)
    transformed_saved = artifacts["preprocessor"].transform(X_first)
    np.testing.assert_allclose(np.asarray(transformed_pipeline, dtype=float), np.asarray(transformed_saved, dtype=float))


def test_saved_outputs_include_v1_baseline_archive_and_optional_orbital_fields_are_optional(artifacts: dict):
    threshold_info = artifacts["threshold"]
    assert threshold_info.get("feature_set") == "v2_orbital"
    assert "orbital_defaults" in threshold_info
    supported = set(FEATURE_COLUMNS)
    assert set(threshold_info["features"]) <= supported
    # The model must depend on orbital elements, not only telemetry.
    assert "moid_au" in threshold_info["features"]
    assert artifacts["explainer"]["features"] == threshold_info["features"]
