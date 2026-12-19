/**
 * Deterministic client-side fallback used ONLY when FastAPI is offline.
 * It is a transparent physics + orbit heuristic, not the trained model.
 * The UI labels its output [SIMULATED_TELEMETRY].
 */
import type {
  ExplainResponse,
  FeatureAttribution,
  ModelMetrics,
  PredictResponse,
  RiskTierValue,
  TelemetryInput,
  TopDriver,
} from "@/utils/api";
import { clamp, sigmoid } from "@/utils/math";

export interface SimulatedResult {
  prediction: PredictResponse;
  explanation: ExplainResponse;
}

// Calibrated so the three tested presets land in Nominal, Watchlist and Hazardous.
const BASE_VALUE = -3.8;
const AU_KM = 149_597_870.7;
const LUNAR_DISTANCE_KM = 384_400;
const ORBITAL_DEFAULTS = { moid_au: 0.0229, eccentricity: 0.4478, perihelion_au: 0.962, inclination_deg: 8.38 };

function signed(value: number, digits = 3): string {
  const sign = value >= 0 ? "+" : "";
  return `${sign}${value.toFixed(digits)} log-odds`;
}

function direction(value: number): "increases_risk" | "decreases_risk" {
  return value >= 0 ? "increases_risk" : "decreases_risk";
}

export function simulateInference(input: TelemetryInput, metrics: ModelMetrics): SimulatedResult {
  const H = input.absolute_magnitude_h;
  const diameterKm = input.diameter_mean_m / 1000;
  const spreadKm = diameterKm * ((Math.sqrt(5) - 1) / (Math.sqrt(5) + 1));
  const missAu = input.miss_dist_au;
  const missKm = missAu * AU_KM;
  const missLunar = missKm / LUNAR_DISTANCE_KM;
  const velocity = input.rel_vel_kps;

  const radiusM = input.diameter_mean_m / 2;
  const massKg = 2600 * (4 / 3) * Math.PI * radiusM ** 3;
  const energyMt = (0.5 * massKg * (velocity * 1000) ** 2) / 4.184e15;

  // Optional orbital inputs: use the supplied value, else the API median, else the dataset fallback.
  const defaults = metrics.orbital_defaults ?? ORBITAL_DEFAULTS;
  const moid = Math.max(1e-6, input.moid_au ?? defaults.moid_au ?? ORBITAL_DEFAULTS.moid_au);
  const ecc = clamp(input.eccentricity ?? defaults.eccentricity ?? ORBITAL_DEFAULTS.eccentricity, 0, 0.999);
  const perihelion = Math.max(1e-3, input.perihelion_au ?? defaults.perihelion_au ?? ORBITAL_DEFAULTS.perihelion_au);
  const inclination = clamp(input.inclination_deg ?? defaults.inclination_deg ?? ORBITAL_DEFAULTS.inclination_deg, 0, 180);
  const semiMajor = perihelion / (1 - ecc);
  const aphelion = semiMajor * (1 + ecc);
  const period = Math.sqrt(Math.max(semiMajor, 1e-9) ** 3);
  const logMoid = Math.log10(moid);

  const sizeTerm = Math.log10(Math.max(input.diameter_mean_m, 1) / 140);
  const distanceTerm = Math.log10(0.12 / missAu);
  const velocityTerm = Math.log10(velocity / 18);

  // Additive terms sum to (logit - BASE_VALUE), so SHAP additivity holds exactly.
  const shap: Record<string, number> = {
    absolute_magnitude_h: 0.28 * (22 - H),
    log_kinetic_energy_mt: 0.55 * sizeTerm + 0.5 * velocityTerm,
    diam_mean_km: 0.3 * sizeTerm,
    diam_spread_km: 0.1 * sizeTerm,
    log_diam_km: 0.15 * sizeTerm,
    rel_velocity_kps: 0.1 * velocityTerm,
    velocity_to_lunar_dist: 0.1 * velocityTerm,
    miss_distance_au: 0.7 * distanceTerm,
    log_miss_au: 0.4 * distanceTerm,
    log_miss_km: 0.3 * distanceTerm,
    // Orbital terms: a low MOID and an elongated, wide orbit raise the score.
    moid_au: 1.15 * clamp((0.06 - moid) / 0.06, -1.2, 1.0),
    log_moid_au: 0.25 * clamp(Math.log10(0.06 / moid), -1.2, 1.2),
    eccentricity: 0.55 * clamp((ecc - 0.4478) / 0.3, -1.2, 1.2),
    inclination_deg: 0.12 * clamp((inclination - 8.38) / 15, -1, 1),
    perihelion_au: 0.25 * clamp((0.962 - perihelion) / 0.3, -1.2, 1.2),
    semi_major_axis_au: 0.3 * clamp((semiMajor - 1.25) / 0.6, -1.2, 1.2),
    aphelion_au: 0.3 * clamp((aphelion - 1.9) / 0.8, -1.2, 1.2),
    orbital_period_y: 0.12 * clamp((period - 1.4) / 0.7, -1.2, 1.2),
  };

  const featureValues: Record<string, number> = {
    absolute_magnitude_h: H,
    log_kinetic_energy_mt: Math.log10(Math.max(energyMt, 1e-9)),
    diam_mean_km: diameterKm,
    diam_spread_km: spreadKm,
    log_diam_km: Math.log10(Math.max(diameterKm, 1e-6)),
    rel_velocity_kps: velocity,
    velocity_to_lunar_dist: velocity / (missLunar + 1e-3),
    miss_distance_au: missAu,
    log_miss_au: Math.log10(Math.max(missAu, 1e-6)),
    log_miss_km: Math.log10(Math.max(missKm, 1)),
    moid_au: moid,
    log_moid_au: logMoid,
    eccentricity: ecc,
    inclination_deg: inclination,
    perihelion_au: perihelion,
    semi_major_axis_au: semiMajor,
    aphelion_au: aphelion,
    orbital_period_y: period,
  };

  // Only explain the features the served model expects (18 for v2, 10 for a v1 fallback).
  const activeFeatures = metrics.features.length
    ? metrics.features.filter((feature) => feature in shap)
    : Object.keys(shap);
  const logit = BASE_VALUE + activeFeatures.reduce((total, feature) => total + shap[feature], 0);
  const probability = clamp(sigmoid(logit), 0, 1);

  let riskTier: RiskTierValue = "NOMINAL";
  let tierLabel = metrics.tier_labels.nominal;
  if (probability >= metrics.threshold) {
    riskTier = "HAZARDOUS";
    tierLabel = metrics.tier_labels.hazardous;
  } else if (probability >= metrics.watchlist_threshold) {
    riskTier = "WATCHLIST";
    tierLabel = metrics.tier_labels.watchlist;
  }

  const contributions: FeatureAttribution[] = activeFeatures
    .map((feature) => {
      const value = shap[feature];
      return {
        feature,
        feature_value: featureValues[feature],
        shap_value: value,
        impact: signed(value),
        direction: direction(value),
      };
    })
    .sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value));

  const topDrivers: TopDriver[] = contributions.slice(0, 3).map((item) => ({
    feature: item.feature,
    impact: item.impact,
    shap_value: item.shap_value,
    direction: item.direction,
  }));

  const rounded = Number(probability.toFixed(6));
  const prediction: PredictResponse = {
    probability: rounded,
    isHazardous: probability >= metrics.threshold,
    tier: tierLabel,
    topDrivers,
    hazard_probability: rounded,
    risk_tier: riskTier,
    threshold_used: metrics.threshold,
    watchlist_threshold: metrics.watchlist_threshold,
    model_name: metrics.model_name,
    calibrated: metrics.calibrated,
    top_shap_contributors: topDrivers,
  };

  const explanation: ExplainResponse = {
    probability: rounded,
    isHazardous: prediction.isHazardous,
    tier: tierLabel,
    risk_tier: riskTier,
    hazard_probability: rounded,
    threshold_used: metrics.threshold,
    calibrated: metrics.calibrated,
    model_name: metrics.model_name,
    base_value: BASE_VALUE,
    output_space: "log_odds",
    contributions,
    topDrivers,
    top_shap_contributors: topDrivers,
  };

  return { prediction, explanation };
}
