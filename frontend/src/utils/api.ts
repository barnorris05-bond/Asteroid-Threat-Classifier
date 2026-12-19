/** Typed client for the FastAPI inference service. */

const LOCAL_API_URL = "http://127.0.0.1:8000";
export const API_URL = (process.env.NEXT_PUBLIC_API_URL?.trim() || LOCAL_API_URL).replace(/\/+$/, "");
export const IS_LOCAL_API = /^https?:\/\/(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?(?:\/|$)/i.test(API_URL);
export const REPO_URL = (process.env.NEXT_PUBLIC_REPO_URL ?? "").trim();

/** Render free-tier services sleep; the first HTTPS request can take up to a minute. */
export const REMOTE_TIMEOUT_MS = 60_000;
export const LOCAL_TIMEOUT_MS = 5_000;

export type RiskTierValue = "NOMINAL" | "WATCHLIST" | "HAZARDOUS";
export type TierKey = "nominal" | "watchlist" | "hazardous";

export interface TelemetryInput {
  absolute_magnitude_h: number;
  diameter_mean_m: number;
  rel_vel_kps: number;
  miss_dist_au: number;
  /** Optional JPL SBDB orbital elements (v2 model). Omitted values use training medians. */
  moid_au?: number;
  eccentricity?: number;
  perihelion_au?: number;
  inclination_deg?: number;
}

export interface TopDriver {
  feature: string;
  impact: string;
  shap_value: number;
  direction: "increases_risk" | "decreases_risk" | string;
}

export interface FeatureAttribution {
  feature: string;
  feature_value: number;
  shap_value: number;
  impact: string;
  direction: "increases_risk" | "decreases_risk" | string;
}

export interface PredictResponse {
  probability: number;
  isHazardous: boolean;
  tier: string;
  topDrivers: TopDriver[];
  hazard_probability: number;
  risk_tier: RiskTierValue;
  threshold_used: number;
  watchlist_threshold: number;
  model_name: string;
  calibrated: boolean;
  top_shap_contributors: TopDriver[];
}

export interface ExplainResponse {
  probability: number;
  isHazardous: boolean;
  tier: string;
  risk_tier: RiskTierValue;
  hazard_probability: number;
  threshold_used: number;
  calibrated: boolean;
  model_name: string;
  base_value: number;
  output_space: string;
  contributions: FeatureAttribution[];
  topDrivers: TopDriver[];
  top_shap_contributors: TopDriver[];
}

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  model_name: string | null;
  model_class: string | null;
  calibrated: boolean | null;
  threshold: number | null;
  watchlist_threshold: number | null;
  version: string;
}

export interface TestMetrics {
  threshold: number;
  fbeta?: number;
  recall: number;
  precision: number;
  f2: number;
  fbeta_score?: number;
  f1?: number;
  accuracy?: number;
  pr_auc: number;
  roc_auc: number;
  brier?: number;
  false_negatives: number;
  false_positives: number;
  true_positives: number;
  true_negatives: number;
  false_negative_rate?: number;
  false_positive_rate?: number;
  support: number;
  positives: number;
  positive_rate?: number;
}

export interface DatasetSummary {
  source: string;
  rows: number;
  unique_asteroids: number;
  pha_rows: number;
  positive_rate_rows: number;
  imbalance_ratio_rows?: number;
  date_min?: string;
  date_max?: string;
}

export interface ShapFeature {
  rank: number;
  feature: string;
  mean_abs_shap: number;
  mean_signed_shap: number;
}

export interface ShapSummary {
  output_space: string;
  base_value: number;
  additivity_max_abs_error?: number;
  top_features: ShapFeature[];
}

export interface CalibrationSummary {
  method?: string;
  applied?: boolean;
  reason?: string;
  n_bins_ece?: number;
  val?: {
    raw_ece?: number;
    raw_brier?: number;
    calibrated_oof_ece?: number;
    calibrated_oof_brier?: number;
    calibrated_in_sample_ece?: number;
    calibrated_in_sample_brier?: number;
  };
}

export interface CvSummaryRow {
  model: string;
  oof_pr_auc: number;
  oof_roc_auc: number;
  oof_recall: number;
  oof_precision: number;
  oof_fbeta: number;
  oof_false_negatives: number;
  fold_pr_auc_mean?: number;
  fold_pr_auc_std?: number;
}

export interface ModelMetrics {
  model_name: string;
  model_class: string;
  calibrated: boolean;
  threshold: number;
  watchlist_threshold: number;
  tier_labels: Record<TierKey, string>;
  recall_floor: number;
  fbeta: number;
  features: string[];
  feature_set?: string;
  orbital_defaults?: Record<string, number>;
  test: TestMetrics;
  test_ece: number;
  validation?: Record<string, unknown>;
  calibration?: CalibrationSummary;
  dataset: DatasetSummary;
  cv_summary?: CvSummaryRow[];
  shap: ShapSummary;
  metadata?: unknown;
  tier_meta?: unknown;
  trained_at?: string;
  version?: string;
}

export class ApiError extends Error {
  status: number;
  constructor(message: string, status = 0) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

interface RequestOptions {
  method?: "GET" | "POST";
  body?: unknown;
  timeoutMs?: number;
  signal?: AbortSignal;
}

async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { method = "GET", body, timeoutMs = IS_LOCAL_API ? LOCAL_TIMEOUT_MS : REMOTE_TIMEOUT_MS, signal } = options;
  const controller = new AbortController();
  let timedOut = false;
  const timer = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  const onAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) controller.abort();
    else signal.addEventListener("abort", onAbort, { once: true });
  }

  try {
    const response = await fetch(`${API_URL}${path}`, {
      method,
      headers: body ? { "Content-Type": "application/json", Accept: "application/json" } : { Accept: "application/json" },
      body: body ? JSON.stringify(body) : undefined,
      signal: controller.signal,
      cache: "no-store",
    });
    if (!response.ok) {
      let detail = `${response.status} ${response.statusText}`;
      try {
        const payload = (await response.json()) as { detail?: unknown };
        if (typeof payload.detail === "string") detail = payload.detail;
        else if (payload.detail) detail = JSON.stringify(payload.detail);
      } catch {
        // Keep the HTTP status text when the body is not JSON.
      }
      throw new ApiError(detail, response.status);
    }
    return (await response.json()) as T;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new ApiError(
        timedOut
          ? `Request timed out after ${Math.round(timeoutMs / 1000)}s. The API may be waking up.`
          : "Request cancelled",
        0,
      );
    }
    if (error instanceof TypeError) {
      throw new ApiError(
        `Network or CORS error: ${error.message}. Check CORS_ORIGINS / CORS_ORIGIN_REGEX on the API.`,
        0,
      );
    }
    if (error instanceof SyntaxError) {
      throw new ApiError(`Invalid JSON response from the API: ${error.message}`, 0);
    }
    throw new ApiError(error instanceof Error ? error.message : "Network error", 0);
  } finally {
    window.clearTimeout(timer);
    if (signal) signal.removeEventListener("abort", onAbort);
  }
}

export function getHealth(timeoutMs = IS_LOCAL_API ? 3_000 : REMOTE_TIMEOUT_MS): Promise<HealthResponse> {
  return request<HealthResponse>("/health", { timeoutMs });
}

export function getMetrics(timeoutMs = IS_LOCAL_API ? LOCAL_TIMEOUT_MS : REMOTE_TIMEOUT_MS): Promise<ModelMetrics> {
  return request<ModelMetrics>("/model/metrics", { timeoutMs });
}

export function postPredict(input: TelemetryInput, signal?: AbortSignal): Promise<PredictResponse> {
  return request<PredictResponse>("/predict", { method: "POST", body: input, signal });
}

export function postExplain(
  input: TelemetryInput,
  topN = 10,
  signal?: AbortSignal,
): Promise<ExplainResponse> {
  return request<ExplainResponse>("/explain", {
    method: "POST",
    body: { ...input, top_n: topN },
    signal,
  });
}
