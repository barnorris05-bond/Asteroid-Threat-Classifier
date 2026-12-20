"""FastAPI inference service for the Asteroid Threat Classifier.

Endpoints: ``GET /health``, ``GET /model/metrics``, ``POST /predict``,
``POST /predict/batch`` and ``POST /explain``.

Run: ``python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000``
"""

from __future__ import annotations

import math
import os
from contextlib import asynccontextmanager
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src import __version__
from src import explain as ex
from src.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ExplainRequest,
    ExplainResponse,
    FeatureAttribution,
    HealthResponse,
    ModelMetricsResponse,
    PredictResponse,
    RiskTier,
    TelemetryInput,
    TopDriver,
)
from src.features import FEATURE_COLUMNS, build_physical_features, telemetry_to_raw_row

DEFAULT_CORS_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000"]
# Vercel gives every preview deployment its own hostname. A regex keeps previews
# working without editing Render environment variables after every deployment.
DEFAULT_CORS_ORIGIN_REGEX = r"^https://.*\.vercel\.app$"


def _strip_wrapping_quotes(value: str) -> str:
    cleaned = value.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
        return cleaned[1:-1].strip()
    return cleaned


def resolve_cors_origins(api_cfg: dict[str, Any]) -> list[str]:
    """Read comma-separated CORS_ORIGINS from the environment, else config defaults."""
    raw = _strip_wrapping_quotes(os.getenv("CORS_ORIGINS", ""))
    if raw:
        origins = [_strip_wrapping_quotes(item).rstrip("/") for item in raw.split(",") if _strip_wrapping_quotes(item)]
        if origins:
            return origins
    configured = api_cfg.get("cors_origins") or DEFAULT_CORS_ORIGINS
    return [_strip_wrapping_quotes(str(item)).rstrip("/") for item in configured if _strip_wrapping_quotes(str(item))]


def resolve_cors_origin_regex() -> str | None:
    """Read CORS_ORIGIN_REGEX from the environment; blank falls back to *.vercel.app."""
    raw = _strip_wrapping_quotes(os.getenv("CORS_ORIGIN_REGEX", ""))
    if raw.lower() in {"none", "off", "disabled"}:
        return None
    return raw or DEFAULT_CORS_ORIGIN_REGEX
from src.utils import config_paths, load_config, read_json

TIER_LABELS_DEFAULT = {
    "hazardous": "TIER 1 // ESCALATE",
    "watchlist": "TIER 2 // ENRICH",
    "nominal": "TIER 3 // BENIGN",
}


class InferenceEngine:
    """Loads the locked artifacts once and serves predictions, metrics and SHAP."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        paths = config_paths(cfg)
        models_dir = paths["models_dir"]
        self.physics = cfg.get("physics")
        self.top_drivers_default = int(cfg["serving"]["api"].get("top_drivers_default", 3))

        model_path = models_dir / "best_model.joblib"
        threshold_path = models_dir / "threshold.json"
        explainer_path = models_dir / "shap_explainer.joblib"
        if not model_path.exists() or not threshold_path.exists() or not explainer_path.exists():
            raise FileNotFoundError(
                f"Serving artifacts are missing in {models_dir}. Run the pipeline (`python -m src.train`) first."
            )

        self.pipeline = joblib.load(model_path)
        self.calibrator = joblib.load(models_dir / "calibrator.joblib")
        self.explainer_bundle = joblib.load(explainer_path)
        self.threshold_info = read_json(threshold_path)
        self.metadata = read_json(models_dir / "model_metadata.json") or {}

        self.features: list[str] = list(self.threshold_info.get("features", FEATURE_COLUMNS))
        if len(self.features) != len(set(self.features)) or not set(self.features) <= set(FEATURE_COLUMNS):
            raise ValueError("threshold.json feature list is not a valid subset of the feature engineering code")
        self.orbital_defaults: dict[str, float] = {
            str(key): float(value) for key, value in dict(self.threshold_info.get("orbital_defaults") or {}).items()
        }
        self.threshold = float(self.threshold_info["threshold"])
        self.watchlist_threshold = float(self.threshold_info["watchlist_threshold"])
        self.model_name = str(self.threshold_info["model_name"])
        self.model_class = str(self.threshold_info.get("model_class", type(self.pipeline.named_steps["classifier"]).__name__))
        self.calibrated = bool(self.threshold_info.get("calibrated", False))
        self.tier_labels = {**TIER_LABELS_DEFAULT, **dict(self.threshold_info.get("tier_labels", {}))}
        self.explainer_space = str(self.explainer_bundle.get("space", "log_odds"))

    # -- feature + probability helpers ---------------------------------------------------

    def _features(self, items: list[TelemetryInput]) -> pd.DataFrame:
        raw_rows = [
            telemetry_to_raw_row(
                item.absolute_magnitude_h,
                item.diameter_mean_m,
                item.rel_vel_kps,
                item.miss_dist_au,
                moid_au=item.moid_au,
                eccentricity=item.eccentricity,
                perihelion_au=item.perihelion_au,
                inclination_deg=item.inclination_deg,
                physics=self.physics,
            )
            for item in items
        ]
        raw = pd.concat(raw_rows, ignore_index=True)
        return build_physical_features(raw, self.physics, self.orbital_defaults)[self.features]

    def _probabilities(self, X: pd.DataFrame) -> np.ndarray:
        if self.calibrator is not None:
            return np.asarray(self.calibrator.predict_proba(X)[:, 1], dtype=float)
        return np.asarray(self.pipeline.predict_proba(X)[:, 1], dtype=float)

    def _shap_rows(self, X: pd.DataFrame, top_n: int) -> list[dict[str, Any]]:
        return ex.local_contributions(self.explainer_bundle, self.pipeline, X, top_n=top_n)

    def _tier(self, probability: float) -> tuple[RiskTier, str]:
        if probability >= self.threshold:
            return RiskTier.HAZARDOUS, self.tier_labels["hazardous"]
        if probability >= self.watchlist_threshold:
            return RiskTier.WATCHLIST, self.tier_labels["watchlist"]
        return RiskTier.NOMINAL, self.tier_labels["nominal"]

    @staticmethod
    def _drivers(shap_row: dict[str, Any]) -> list[TopDriver]:
        return [
            TopDriver(
                feature=item["feature"],
                impact=item["impact"],
                shap_value=float(item["shap_value"]),
                direction=item["direction"],
            )
            for item in shap_row["top_drivers"]
        ]

    def _responses(self, X: pd.DataFrame, top_n: int) -> tuple[list[PredictResponse], list[dict[str, Any]]]:
        probabilities = self._probabilities(X)
        shap_rows = self._shap_rows(X, top_n)
        responses: list[PredictResponse] = []
        for probability, shap_row in zip(probabilities, shap_rows):
            prob = float(np.clip(probability, 0.0, 1.0))
            tier, tier_label = self._tier(prob)
            drivers = self._drivers(shap_row)
            rounded = round(prob, 6)
            responses.append(
                PredictResponse(
                    probability=rounded,
                    isHazardous=bool(prob >= self.threshold),
                    tier=tier_label,
                    topDrivers=drivers,
                    hazard_probability=rounded,
                    risk_tier=tier,
                    threshold_used=self.threshold,
                    watchlist_threshold=self.watchlist_threshold,
                    model_name=self.model_name,
                    calibrated=self.calibrated,
                    top_shap_contributors=drivers,
                )
            )
        return responses, shap_rows

    # -- public operations ---------------------------------------------------------------

    def predict(self, items: list[TelemetryInput], top_n: int | None = None) -> list[PredictResponse]:
        X = self._features(items)
        responses, _ = self._responses(X, top_n or self.top_drivers_default)
        return responses

    def explain(self, request: ExplainRequest) -> ExplainResponse:
        X = self._features([request])
        responses, shap_rows = self._responses(X, request.top_n)
        response = responses[0]
        shap_row = shap_rows[0]
        return ExplainResponse(
            probability=response.probability,
            isHazardous=response.isHazardous,
            tier=response.tier,
            risk_tier=response.risk_tier,
            hazard_probability=response.hazard_probability,
            threshold_used=self.threshold,
            calibrated=self.calibrated,
            model_name=self.model_name,
            base_value=float(shap_row["base_value"]),
            output_space=str(shap_row["space"]),
            contributions=[FeatureAttribution(**item) for item in shap_row["contributions"]],
            topDrivers=response.topDrivers,
            top_shap_contributors=response.top_shap_contributors,
        )

    def metrics(self) -> dict[str, Any]:
        metadata = dict(self.metadata)
        return {
            "model_name": self.model_name,
            "model_class": self.model_class,
            "calibrated": self.calibrated,
            "threshold": self.threshold,
            "watchlist_threshold": self.watchlist_threshold,
            "tier_labels": self.tier_labels,
            "orbital_defaults": self.orbital_defaults,
            "recall_floor": float(self.threshold_info["recall_floor"]),
            "fbeta": float(self.threshold_info["fbeta"]),
            "features": self.features,
            "test": metadata.get("test", {}),
            "test_ece": metadata.get("test_ece"),
            "validation": metadata.get("validation", {}),
            "calibration": metadata.get("calibration", {}),
            "dataset": metadata.get("dataset", {}),
            "cv_summary": metadata.get("cv_summary", []),
            "shap": metadata.get("shap", {}),
            "trained_at": metadata.get("trained_at"),
            "version": metadata.get("version", __version__),
            "tier_meta": self.metadata,
        }

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model_loaded": True,
            "model_name": self.model_name,
            "model_class": self.model_class,
            "calibrated": self.calibrated,
            "threshold": self.threshold,
            "watchlist_threshold": self.watchlist_threshold,
            "version": __version__,
        }


def _sanitize_non_finite(value: Any) -> Any:
    """Replace NaN/Infinity so validation error payloads stay valid JSON."""
    if isinstance(value, float):
        return str(value) if not math.isfinite(value) else value
    if isinstance(value, dict):
        return {key: _sanitize_non_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_non_finite(item) for item in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, BaseException):
        return str(value)
    return value


def create_app(cfg: dict[str, Any] | None = None, engine: InferenceEngine | None = None) -> FastAPI:
    """Application factory (used by uvicorn and by tests)."""
    config = cfg or load_config()
    api_cfg = config["serving"]["api"]
    state: dict[str, Any] = {"engine": engine}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["engine"] is None:
            state["engine"] = InferenceEngine(config)
        yield
        state["engine"] = None

    app = FastAPI(
        title=api_cfg["title"],
        version=api_cfg["version"],
        description=(
            "Recall-first PHA hazard classifier trained on real NASA close-approach data. "
            "Mode B: close-approach telemetry plus optional JPL SBDB orbital elements."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolve_cors_origins(api_cfg),
        allow_origin_regex=resolve_cors_origin_regex(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        max_age=3600,
    )

    def get_engine() -> InferenceEngine:
        current = state.get("engine")
        if current is None:  # pragma: no cover - only reachable without lifespan
            current = InferenceEngine(config)
            state["engine"] = current
        return current

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        # The default handler crashes when rejected input contains NaN/Infinity.
        detail = _sanitize_non_finite(jsonable_encoder(exc.errors()))
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": "Internal inference service error."})

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> dict[str, Any]:
        return get_engine().health()

    @app.get("/model/metrics", response_model=ModelMetricsResponse, tags=["model"])
    def model_metrics() -> dict[str, Any]:
        try:
            return get_engine().metrics()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/predict", response_model=PredictResponse, tags=["inference"])
    def predict(payload: TelemetryInput) -> PredictResponse:
        try:
            return get_engine().predict([payload])[0]
        except (ValueError, FloatingPointError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid telemetry: {exc}") from exc

    @app.post("/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
    def predict_batch(payload: BatchPredictRequest) -> BatchPredictResponse:
        try:
            results = get_engine().predict(list(payload.items))
        except (ValueError, FloatingPointError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid telemetry: {exc}") from exc
        return BatchPredictResponse(
            count=len(results),
            hazardous_count=sum(1 for item in results if item.risk_tier == RiskTier.HAZARDOUS),
            watchlist_count=sum(1 for item in results if item.risk_tier == RiskTier.WATCHLIST),
            nominal_count=sum(1 for item in results if item.risk_tier == RiskTier.NOMINAL),
            results=results,
        )

    @app.post("/explain", response_model=ExplainResponse, tags=["inference"])
    def explain(payload: ExplainRequest) -> ExplainResponse:
        try:
            return get_engine().explain(payload)
        except (ValueError, FloatingPointError) as exc:
            raise HTTPException(status_code=422, detail=f"Invalid telemetry: {exc}") from exc

    return app


app = create_app()
