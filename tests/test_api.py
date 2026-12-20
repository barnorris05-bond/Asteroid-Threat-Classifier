"""FastAPI endpoint, contract and error-handling tests (real saved artifacts)."""

from __future__ import annotations

import re
from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.features import FEATURE_COLUMNS, build_physical_features, telemetry_to_raw_row
from src.utils import load_config, read_json

INTERESTING_PAYLOAD = {
    "absolute_magnitude_h": 20.4,
    "diameter_mean_m": 280.0,
    "rel_vel_kps": 18.5,
    "miss_dist_au": 0.032,
}
HAZARD_LIKE_PAYLOAD = {
    "absolute_magnitude_h": 18.0,
    "diameter_mean_m": 800.0,
    "rel_vel_kps": 25.0,
    "miss_dist_au": 0.01,
}
NOMINAL_LIKE_PAYLOAD = {
    "absolute_magnitude_h": 30.0,
    "diameter_mean_m": 5.0,
    "rel_vel_kps": 5.0,
    "miss_dist_au": 0.9,
}
ORBITAL_PAYLOAD = {
    **INTERESTING_PAYLOAD,
    "moid_au": 0.018,
    "eccentricity": 0.51,
    "perihelion_au": 0.82,
    "inclination_deg": 9.4,
}
FOUR_FIELD_ORBIT_TEST = {
    "absolute_magnitude_h": 23.0,
    "diameter_mean_m": 45.0,
    "rel_vel_kps": 11.0,
    "miss_dist_au": 0.14,
}


@pytest.fixture(scope="module")
def app_config() -> dict:
    return load_config()


@pytest.fixture(scope="module")
def client(project_root: Path, app_config: dict):
    if not (project_root / "models" / "best_model.joblib").exists():
        pytest.skip("Model artifacts missing; run `python -m src.train` first")
    from src.api.main import create_app

    app = create_app(app_config)
    with TestClient(app) as test_client:
        yield test_client


def _expected_probability(payload: dict, project_root: Path, cfg: dict) -> tuple[float, float, dict]:
    models_dir = project_root / "models"
    pipeline = joblib.load(models_dir / "best_model.joblib")
    calibrator = joblib.load(models_dir / "calibrator.joblib")
    threshold_info = read_json(models_dir / "threshold.json")
    raw = telemetry_to_raw_row(**payload, physics=cfg["physics"])
    features = list(threshold_info.get("features") or FEATURE_COLUMNS)
    X = build_physical_features(raw, cfg["physics"], threshold_info.get("orbital_defaults"))[features]
    if calibrator is not None:
        probability = float(calibrator.predict_proba(X)[:, 1][0])
    else:
        probability = float(pipeline.predict_proba(X)[:, 1][0])
    return probability, float(threshold_info["threshold"]), threshold_info


# --------------------------------------------------------------------------------------
# System and model endpoints
# --------------------------------------------------------------------------------------


def test_health_endpoint(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] in {"logistic_regression", "random_forest", "xgboost", "lightgbm"}
    assert 0.0 < body["threshold"] < 1.0
    assert 0.0 < body["watchlist_threshold"] < body["threshold"]


def test_model_metrics_endpoint_matches_saved_metadata(client: TestClient, project_root: Path):
    response = client.get("/model/metrics")
    assert response.status_code == 200
    body = response.json()
    metadata = read_json(project_root / "models" / "model_metadata.json")
    assert body["model_name"] == metadata["model_name"]
    assert body["threshold"] == pytest.approx(metadata["threshold"])
    assert body["watchlist_threshold"] == pytest.approx(metadata["watchlist_threshold"])
    assert body["calibrated"] == metadata["calibrated"]
    assert body["recall_floor"] == pytest.approx(0.98)
    assert body["features"] == FEATURE_COLUMNS
    assert body["test"]["recall"] == pytest.approx(metadata["test"]["recall"])
    assert body["test"]["false_negatives"] == metadata["test"]["false_negatives"]
    assert body["dataset"]["source"] == "jpl_cad"
    assert body["tier_labels"]["hazardous"] == "TIER 1 // ESCALATE"


def test_openapi_lists_all_contract_endpoints(client: TestClient):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    paths = response.json()["paths"]
    assert {"/health", "/model/metrics", "/predict", "/predict/batch", "/explain"} <= set(paths)
    predict_schema = response.json()["components"]["schemas"]["TelemetryInput"]
    assert set(predict_schema["required"]) == {"absolute_magnitude_h", "diameter_mean_m", "rel_vel_kps", "miss_dist_au"}
    # v2 orbital fields are optional in the schema (backward compatible with v1 payloads).
    for optional in ("moid_au", "eccentricity", "perihelion_au", "inclination_deg"):
        assert optional in predict_schema["properties"]
        assert optional not in predict_schema["required"]


# --------------------------------------------------------------------------------------
# /predict
# --------------------------------------------------------------------------------------


def test_predict_accepts_frontend_payload_and_matches_saved_model(client: TestClient, project_root: Path, app_config: dict):
    response = client.post("/predict", json=INTERESTING_PAYLOAD)
    assert response.status_code == 200, response.text
    body = response.json()

    expected_probability, threshold, threshold_info = _expected_probability(INTERESTING_PAYLOAD, project_root, app_config)
    assert body["probability"] == pytest.approx(expected_probability, abs=1e-6)
    assert body["hazard_probability"] == body["probability"]
    assert body["threshold_used"] == pytest.approx(threshold)
    assert body["watchlist_threshold"] == pytest.approx(threshold_info["watchlist_threshold"])
    assert body["isHazardous"] == (expected_probability >= threshold)
    assert body["model_name"] == threshold_info["model_name"]
    assert body["calibrated"] == threshold_info["calibrated"]
    assert 0.0 <= body["probability"] <= 1.0

    # Tier mapping and labels.
    labels = threshold_info["tier_labels"]
    probability = body["probability"]
    if probability >= threshold:
        assert body["risk_tier"] == "HAZARDOUS"
        assert body["tier"] == labels["hazardous"]
    elif probability >= threshold_info["watchlist_threshold"]:
        assert body["risk_tier"] == "WATCHLIST"
        assert body["tier"] == labels["watchlist"]
    else:
        assert body["risk_tier"] == "NOMINAL"
        assert body["tier"] == labels["nominal"]

    # Top SHAP drivers (camelCase for the future frontend + snake_case alias).
    drivers = body["topDrivers"]
    assert len(drivers) == 3
    assert drivers == body["top_shap_contributors"]
    for driver in drivers:
        assert driver["feature"] in FEATURE_COLUMNS
        assert driver["direction"] in {"increases_risk", "decreases_risk"}
        assert re.match(r"^[+-]\d+\.\d{3} (log-odds|probability)$", driver["impact"])
    magnitudes = [abs(driver["shap_value"]) for driver in drivers]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_predict_extreme_telemetry_maps_to_expected_tiers(client: TestClient):
    hazardous = client.post("/predict", json=HAZARD_LIKE_PAYLOAD)
    assert hazardous.status_code == 200
    hazard_body = hazardous.json()
    assert hazard_body["isHazardous"] is True
    assert hazard_body["risk_tier"] == "HAZARDOUS"
    assert hazard_body["tier"] == "TIER 1 // ESCALATE"

    nominal = client.post("/predict", json=NOMINAL_LIKE_PAYLOAD)
    assert nominal.status_code == 200
    nominal_body = nominal.json()
    assert nominal_body["isHazardous"] is False
    assert nominal_body["risk_tier"] == "NOMINAL"
    assert nominal_body["tier"] == "TIER 3 // BENIGN"
    assert hazard_body["probability"] > nominal_body["probability"]


@pytest.mark.parametrize(
    "payload",
    [
        {"diameter_mean_m": 280.0, "rel_vel_kps": 18.5, "miss_dist_au": 0.032},  # missing H
        {**INTERESTING_PAYLOAD, "unexpected_field": 1},  # extra field
        {**INTERESTING_PAYLOAD, "absolute_magnitude_h": 9.9},  # below lower bound
        {**INTERESTING_PAYLOAD, "absolute_magnitude_h": 35.1},  # above upper bound
        {**INTERESTING_PAYLOAD, "diameter_mean_m": 0.0},  # non-positive diameter
        {**INTERESTING_PAYLOAD, "rel_vel_kps": -1.0},  # negative velocity
        {**INTERESTING_PAYLOAD, "rel_vel_kps": 150.0},  # above velocity bound
        {**INTERESTING_PAYLOAD, "miss_dist_au": 0.0},  # zero miss distance
        {**INTERESTING_PAYLOAD, "miss_dist_au": 5.0},  # above miss-distance bound
        {**INTERESTING_PAYLOAD, "absolute_magnitude_h": "twenty"},  # wrong type
        {**INTERESTING_PAYLOAD, "diameter_mean_m": None},  # null
    ],
)
def test_predict_rejects_malformed_payloads(client: TestClient, payload: dict):
    response = client.post("/predict", json=payload)
    assert response.status_code == 422, response.text
    assert "detail" in response.json()


def test_predict_rejects_non_finite_numbers(client: TestClient):
    raw = '{"absolute_magnitude_h": NaN, "diameter_mean_m": 280.0, "rel_vel_kps": 18.5, "miss_dist_au": 0.032}'
    response = client.post("/predict", content=raw, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    raw_inf = '{"absolute_magnitude_h": 20.0, "diameter_mean_m": Infinity, "rel_vel_kps": 18.5, "miss_dist_au": 0.032}'
    response_inf = client.post("/predict", content=raw_inf, headers={"Content-Type": "application/json"})
    assert response_inf.status_code == 422
    response_empty = client.post("/predict", content=b"", headers={"Content-Type": "application/json"})
    assert response_empty.status_code == 422


# --------------------------------------------------------------------------------------
# /predict/batch
# --------------------------------------------------------------------------------------


def test_batch_prediction_returns_consistent_counts(client: TestClient):
    items = [INTERESTING_PAYLOAD, HAZARD_LIKE_PAYLOAD, NOMINAL_LIKE_PAYLOAD]
    response = client.post("/predict/batch", json={"items": items})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["count"] == 3
    assert len(body["results"]) == 3
    assert body["hazardous_count"] == sum(1 for item in body["results"] if item["risk_tier"] == "HAZARDOUS")
    assert body["watchlist_count"] == sum(1 for item in body["results"] if item["risk_tier"] == "WATCHLIST")
    assert body["nominal_count"] == sum(1 for item in body["results"] if item["risk_tier"] == "NOMINAL")
    assert body["hazardous_count"] + body["watchlist_count"] + body["nominal_count"] == 3
    assert body["results"][1]["risk_tier"] == "HAZARDOUS"
    assert body["results"][2]["risk_tier"] == "NOMINAL"

    # Batch results equal single-prediction results.
    single = client.post("/predict", json=HAZARD_LIKE_PAYLOAD).json()
    assert body["results"][1]["probability"] == pytest.approx(single["probability"])
    assert body["results"][1]["topDrivers"] == single["topDrivers"]


def test_batch_rejects_empty_oversized_and_invalid_items(client: TestClient):
    assert client.post("/predict/batch", json={"items": []}).status_code == 422
    assert client.post("/predict/batch", json={"items": [{**INTERESTING_PAYLOAD, "absolute_magnitude_h": 99.0}]}).status_code == 422
    assert client.post("/predict/batch", json={"items": [INTERESTING_PAYLOAD] * 501}).status_code == 422
    assert client.post("/predict/batch", json={"predictions": [INTERESTING_PAYLOAD]}).status_code == 422


# --------------------------------------------------------------------------------------
# /explain
# --------------------------------------------------------------------------------------


def test_explain_returns_full_shap_breakdown(client: TestClient):
    response = client.post("/explain", json={**INTERESTING_PAYLOAD, "top_n": 4})
    assert response.status_code == 200, response.text
    body = response.json()
    contributions = body["contributions"]
    assert len(contributions) == len(FEATURE_COLUMNS)
    assert {item["feature"] for item in contributions} == set(FEATURE_COLUMNS)
    magnitudes = [abs(item["shap_value"]) for item in contributions]
    assert magnitudes == sorted(magnitudes, reverse=True)
    assert len(body["topDrivers"]) == 4
    assert body["topDrivers"] == body["top_shap_contributors"]
    assert body["output_space"] in {"log_odds", "probability"}
    assert isinstance(body["base_value"], float)
    assert body["threshold_used"] > 0

    predict_body = client.post("/predict", json=INTERESTING_PAYLOAD).json()
    assert body["probability"] == pytest.approx(predict_body["probability"])
    assert body["risk_tier"] == predict_body["risk_tier"]
    assert body["tier"] == predict_body["tier"]
    assert body["isHazardous"] == predict_body["isHazardous"]


def test_explain_validates_top_n_and_telemetry(client: TestClient):
    assert client.post("/explain", json={**INTERESTING_PAYLOAD, "top_n": 0}).status_code == 422
    assert client.post("/explain", json={**INTERESTING_PAYLOAD, "top_n": 11}).status_code == 422
    assert client.post("/explain", json={"absolute_magnitude_h": 20.4}).status_code == 422


# --------------------------------------------------------------------------------------
# CORS for the future localhost:3000 frontend
# --------------------------------------------------------------------------------------


def test_cors_preflight_allows_localhost_frontend(client: TestClient):
    response = client.options(
        "/predict",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"},
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert "POST" in response.headers.get("access-control-allow-methods", "")

    simple = client.get("/health", headers={"Origin": "http://localhost:3000"})
    assert simple.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_cors_does_not_allow_unknown_origin(client: TestClient):
    response = client.options(
        "/predict",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert response.headers.get("access-control-allow-origin") is None


def test_cors_origins_env_override_supports_vercel_urls(app_config: dict, monkeypatch):
    monkeypatch.setenv(
        "CORS_ORIGINS",
        "https://asteroid-observatory.vercel.app, https://asteroid-preview-123.vercel.app/",
    )
    from src.api.main import create_app

    app = create_app(app_config)
    with TestClient(app) as env_client:
        for origin in ("https://asteroid-observatory.vercel.app", "https://asteroid-preview-123.vercel.app"):
            response = env_client.options(
                "/predict",
                headers={"Origin": origin, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"},
            )
            assert response.status_code == 200
            assert response.headers.get("access-control-allow-origin") == origin
        blocked = env_client.options(
            "/predict",
            headers={"Origin": "https://not-allowed.example", "Access-Control-Request-Method": "POST"},
        )
        assert blocked.headers.get("access-control-allow-origin") is None


def test_cors_preflight_allows_any_vercel_preview(client: TestClient):
    """A new Vercel preview hostname must work without editing Render env vars."""
    origin = "https://asteroid-threat-classifier-git-main-barnorris05-bond.vercel.app"
    response = client.options(
        "/predict",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == origin
    allowed_methods = response.headers.get("access-control-allow-methods", "")
    allowed_headers = response.headers.get("access-control-allow-headers", "").lower()
    assert allowed_methods == "*" or "POST" in allowed_methods
    assert allowed_headers == "*" or "content-type" in allowed_headers


def test_cors_origin_regex_env_override(app_config: dict, monkeypatch):
    """CORS_ORIGIN_REGEX can replace the built-in *.vercel.app rule."""
    monkeypatch.setenv("CORS_ORIGIN_REGEX", r"^https://preview-[a-z0-9-]+\.example\.com$")
    from src.api.main import create_app

    app = create_app(app_config)
    with TestClient(app) as env_client:
        allowed = env_client.options(
            "/predict",
            headers={"Origin": "https://preview-abc-123.example.com", "Access-Control-Request-Method": "POST"},
        )
        assert allowed.status_code == 200
        assert allowed.headers.get("access-control-allow-origin") == "https://preview-abc-123.example.com"
        blocked = env_client.options(
            "/predict",
            headers={"Origin": "https://asteroid-threat-classifier.vercel.app", "Access-Control-Request-Method": "POST"},
        )
        assert blocked.headers.get("access-control-allow-origin") is None


def test_cors_handles_quoted_or_blank_env_vars(app_config: dict, monkeypatch):
    """Quoted or blank CORS env vars on Render must not break Vercel preflights."""
    monkeypatch.setenv("CORS_ORIGIN_REGEX", "'^https://.*[.]vercel[.]app$'")
    monkeypatch.setenv("CORS_ORIGINS", ' "https://custom-observatory.example.org/" ')
    from src.api.main import create_app

    app = create_app(app_config)
    with TestClient(app) as env_client:
        vercel = env_client.options(
            "/predict",
            headers={
                "Origin": "https://asteroid-threat-classifier.vercel.app",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert vercel.status_code == 200
        assert vercel.headers.get("access-control-allow-origin") == "https://asteroid-threat-classifier.vercel.app"
        assert vercel.headers.get("access-control-max-age") == "3600"

        custom = env_client.options(
            "/predict",
            headers={"Origin": "https://custom-observatory.example.org", "Access-Control-Request-Method": "POST"},
        )
        assert custom.status_code == 200
        assert custom.headers.get("access-control-allow-origin") == "https://custom-observatory.example.org"

    monkeypatch.setenv("CORS_ORIGIN_REGEX", "")
    app_blank = create_app(app_config)
    with TestClient(app_blank) as blank_client:
        vercel_blank = blank_client.options(
            "/predict",
            headers={"Origin": "https://asteroid-threat-classifier.vercel.app", "Access-Control-Request-Method": "POST"},
        )
        assert vercel_blank.status_code == 200
        assert vercel_blank.headers.get("access-control-allow-origin") == "https://asteroid-threat-classifier.vercel.app"


# --------------------------------------------------------------------------------------
# Optional v2 orbital fields and default imputation
# -------------------------------------------------------------------------------------- 


def test_predict_accepts_optional_orbital_fields_and_matches_saved_model(client: TestClient, project_root: Path, app_config: dict):
    response = client.post("/predict", json=ORBITAL_PAYLOAD)
    assert response.status_code == 200, response.text
    body = response.json()
    expected_probability, threshold, _ = _expected_probability(ORBITAL_PAYLOAD, project_root, app_config)
    assert body["probability"] == pytest.approx(expected_probability, abs=1e-6)
    assert body["threshold_used"] == pytest.approx(threshold)
    assert body["isHazardous"] == (expected_probability >= threshold)

    plain = client.post("/predict", json=INTERESTING_PAYLOAD)
    assert plain.status_code == 200
    # The optional orbital elements must actually affect the v2 model margin.
    # Compare /explain margins rather than calibrated probabilities: at this
    # payload both calibrated scores can saturate at 1.0 even though the raw
    # XGBoost margin (and therefore the TreeSHAP explanation) differs.
    explain_orbital = client.post("/explain", json=ORBITAL_PAYLOAD)
    explain_plain = client.post("/explain", json=INTERESTING_PAYLOAD)
    assert explain_orbital.status_code == 200 and explain_plain.status_code == 200
    orbital_body = explain_orbital.json()
    plain_body = explain_plain.json()
    orbital_shap = {item["feature"]: item["shap_value"] for item in orbital_body["contributions"]}
    plain_shap = {item["feature"]: item["shap_value"] for item in plain_body["contributions"]}
    assert orbital_shap["moid_au"] != pytest.approx(plain_shap["moid_au"], abs=1e-6)
    orbital_margin = orbital_body["base_value"] + sum(orbital_shap.values())
    plain_margin = plain_body["base_value"] + sum(plain_shap.values())
    assert orbital_margin != pytest.approx(plain_margin, abs=1e-6)


def test_predict_omitted_orbital_fields_match_explicit_saved_medians(client: TestClient, project_root: Path):
    threshold_info = read_json(project_root / "models" / "threshold.json")
    defaults = threshold_info["orbital_defaults"]
    explicit = {**FOUR_FIELD_ORBIT_TEST, **defaults}
    omitted_response = client.post("/predict", json=FOUR_FIELD_ORBIT_TEST)
    explicit_response = client.post("/predict", json=explicit)
    assert omitted_response.status_code == 200, omitted_response.text
    assert explicit_response.status_code == 200, explicit_response.text
    assert omitted_response.json()["probability"] == pytest.approx(explicit_response.json()["probability"], abs=1e-7)


def test_explain_and_batch_accept_optional_orbital_fields(client: TestClient, project_root: Path, app_config: dict):
    explain = client.post("/explain", json={**ORBITAL_PAYLOAD, "top_n": 10})
    assert explain.status_code == 200, explain.text
    body = explain.json()
    assert len(body["contributions"]) == len(FEATURE_COLUMNS)
    assert "moid_au" in {item["feature"] for item in body["contributions"]}
    expected_probability, _, _ = _expected_probability(ORBITAL_PAYLOAD, project_root, app_config)
    assert body["probability"] == pytest.approx(expected_probability, abs=1e-6)

    batch = client.post("/predict/batch", json={"items": [ORBITAL_PAYLOAD, INTERESTING_PAYLOAD]})
    assert batch.status_code == 200, batch.text
    assert batch.json()["count"] == 2


@pytest.mark.parametrize(
    "overrides",
    [
        {"moid_au": -0.01},
        {"moid_au": 6.0},
        {"eccentricity": -0.1},
        {"eccentricity": 1.0},
        {"perihelion_au": 0.0},
        {"perihelion_au": 25.0},
        {"inclination_deg": -1.0},
        {"inclination_deg": 181.0},
        {"moid_au": "close"},
    ],
)
def test_predict_rejects_invalid_orbital_fields(client: TestClient, overrides: dict):
    response = client.post("/predict", json={**INTERESTING_PAYLOAD, **overrides})
    assert response.status_code == 422, response.text
    assert "detail" in response.json()


def test_predict_accepts_null_orbital_fields_as_omitted(client: TestClient):
    payload = {**INTERESTING_PAYLOAD, "moid_au": None, "eccentricity": None, "perihelion_au": None, "inclination_deg": None}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200, response.text
    baseline = client.post("/predict", json=INTERESTING_PAYLOAD)
    assert response.json()["probability"] == pytest.approx(baseline.json()["probability"], abs=1e-7)
