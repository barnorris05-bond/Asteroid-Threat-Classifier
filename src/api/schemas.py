"""Strict Pydantic v2 request/response models for the inference API.

The request fields match the future frontend ThreatConsole payload exactly:
``absolute_magnitude_h``, ``diameter_mean_m``, ``rel_vel_kps``, ``miss_dist_au``.
Responses expose both the frontend-facing keys (``probability``, ``isHazardous``,
``tier``, ``topDrivers``) and the explicit snake_case contract
(``hazard_probability``, ``risk_tier``, ``threshold_used``, ``top_shap_contributors``).
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class RiskTier(str, Enum):
    """Risk routing tier derived from the calibrated hazard probability."""

    NOMINAL = "NOMINAL"
    WATCHLIST = "WATCHLIST"
    HAZARDOUS = "HAZARDOUS"


class TelemetryInput(BaseModel):
    """Close-approach telemetry plus optional JPL SBDB orbital elements.

    The four telemetry fields are required (v1-compatible). The orbital fields are
    optional; when omitted, the API fills them with training medians.
    """

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "examples": [
                {
                    "absolute_magnitude_h": 20.4,
                    "diameter_mean_m": 280.0,
                    "rel_vel_kps": 18.5,
                    "miss_dist_au": 0.032,
                },
                {
                    "absolute_magnitude_h": 20.4,
                    "diameter_mean_m": 280.0,
                    "rel_vel_kps": 18.5,
                    "miss_dist_au": 0.032,
                    "moid_au": 0.018,
                    "eccentricity": 0.51,
                    "perihelion_au": 0.82,
                    "inclination_deg": 9.4,
                },
            ]
        },
    )

    absolute_magnitude_h: float = Field(
        ..., ge=10.0, le=35.0, description="Absolute magnitude H (lower = larger/brighter asteroid)."
    )
    diameter_mean_m: float = Field(
        ..., gt=0.0, le=1_000_000.0, description="Mean estimated diameter in metres."
    )
    rel_vel_kps: float = Field(
        ..., gt=0.0, le=100.0, description="Relative velocity at close approach in km/s."
    )
    miss_dist_au: float = Field(
        ..., ge=1.0e-6, le=1.0, description="Miss distance at close approach in astronomical units."
    )
    # Optional v2 orbital elements from JPL SBDB (omitted -> training-median imputation).
    moid_au: float | None = Field(
        default=None, ge=0.0, le=5.0, description="Earth MOID in AU (optional)."
    )
    eccentricity: float | None = Field(
        default=None, ge=0.0, lt=1.0, description="Orbital eccentricity, 0 <= e < 1 (optional)."
    )
    perihelion_au: float | None = Field(
        default=None, gt=0.0, le=20.0, description="Perihelion distance q in AU (optional)."
    )
    inclination_deg: float | None = Field(
        default=None, ge=0.0, le=180.0, description="Orbital inclination in degrees (optional)."
    )


class TopDriver(BaseModel):
    """One SHAP attribution formatted for the UI and for API consumers."""

    feature: str = Field(..., description="Feature name from the model feature list.")
    impact: str = Field(..., description="Signed contribution, e.g. '+0.412 log-odds'.")
    shap_value: float = Field(..., description="Raw SHAP value for the hazardous class.")
    direction: str = Field(..., description="'increases_risk' or 'decreases_risk'.")


class PredictResponse(BaseModel):
    """Hazard prediction for one asteroid."""

    # Frontend-facing keys (camelCase, same names as the ThreatConsole interface).
    probability: float = Field(..., ge=0.0, le=1.0, description="Hazard probability after calibration (if applied).")
    isHazardous: bool = Field(..., description="True when probability >= threshold_used.")
    tier: str = Field(..., description="Frontend tier label, e.g. 'TIER 1 // ESCALATE'.")
    topDrivers: list[TopDriver] = Field(..., description="Top SHAP contributors, largest |SHAP| first.")

    # Explicit snake_case contract.
    hazard_probability: float = Field(..., ge=0.0, le=1.0)
    risk_tier: RiskTier
    threshold_used: float = Field(..., ge=0.0, le=1.0)
    watchlist_threshold: float = Field(..., ge=0.0, le=1.0)
    model_name: str
    calibrated: bool
    top_shap_contributors: list[TopDriver]


class BatchPredictRequest(BaseModel):
    """Batch prediction request (1 to 500 telemetry items)."""

    model_config = ConfigDict(extra="forbid")
    items: list[TelemetryInput] = Field(..., min_length=1, max_length=500)


class BatchPredictResponse(BaseModel):
    """Batch prediction result with tier counts."""

    count: int
    hazardous_count: int
    watchlist_count: int
    nominal_count: int
    results: list[PredictResponse]


class ExplainRequest(TelemetryInput):
    """Explainability request: telemetry plus how many drivers to return."""

    top_n: int = Field(default=3, ge=1, le=10, description="Number of top drivers to include.")


class FeatureAttribution(BaseModel):
    """SHAP attribution for a single feature."""

    feature: str
    feature_value: float
    shap_value: float
    impact: str
    direction: str


class ExplainResponse(BaseModel):
    """Full SHAP explanation for one asteroid."""

    probability: float = Field(..., ge=0.0, le=1.0)
    isHazardous: bool
    tier: str
    risk_tier: RiskTier
    hazard_probability: float = Field(..., ge=0.0, le=1.0)
    threshold_used: float
    calibrated: bool
    model_name: str
    base_value: float = Field(..., description="Expected model output (SHAP base value).")
    output_space: str = Field(..., description="'log_odds' or 'probability'.")
    contributions: list[FeatureAttribution] = Field(..., description="All features, largest |SHAP| first.")
    topDrivers: list[TopDriver]
    top_shap_contributors: list[TopDriver]


class HealthResponse(BaseModel):
    """Service health check."""

    status: str
    model_loaded: bool
    model_name: str | None = None
    model_class: str | None = None
    calibrated: bool | None = None
    threshold: float | None = None
    watchlist_threshold: float | None = None
    version: str


class ModelMetricsResponse(BaseModel):
    """Everything the frontend needs to display verified model metrics."""

    model_config = ConfigDict(extra="allow")

    model_name: str
    model_class: str
    calibrated: bool
    threshold: float
    watchlist_threshold: float
    tier_labels: dict[str, str]
    recall_floor: float
    fbeta: float
    features: list[str]
    test: dict[str, Any]
    test_ece: float
    validation: dict[str, Any]
    calibration: dict[str, Any]
    dataset: dict[str, Any]
    metadata: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    """Error payload shape used by FastAPI for 4xx responses."""

    detail: Any
