"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowLeft,
  BookOpen,
  ChevronRight,
  Radar,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
} from "lucide-react";
import type { BackendStatus } from "@/components/dom/HudNavbar";
import { InfoModal } from "@/components/dom/InfoModal";
import type { ExplainResponse, ModelMetrics, PredictResponse, TelemetryInput } from "@/utils/api";
import { API_URL, getActiveApiUrl, postExplain, postPredict } from "@/utils/api";
import { simulateInference } from "@/utils/fallbackEngine";
import {
  DEFAULT_TELEMETRY,
  FEATURE_LABELS,
  FEATURE_SHORT_LABELS,
  PRESETS,
  TELEMETRY_BOUNDS,
  type PresetKey,
} from "@/utils/presets";
import { formatPercent, sigmoid } from "@/utils/math";

interface ThreatConsoleProps {
  initialPreset?: PresetKey;
  metrics: ModelMetrics;
  backendStatus: BackendStatus;
  backendError?: string | null;
  onRetryBackend: () => Promise<void> | void;
}

type ResultSource = "live" | "simulated" | null;

const TIER_STYLES: Record<
  string,
  { text: string; border: string; bg: string; fill: string; label: string }
> = {
  NOMINAL: {
    text: "text-cyber",
    border: "border-cyber/25",
    bg: "bg-cyber/[0.05]",
    fill: "from-cyber/50 to-cyber",
    label: "Likely benign",
  },
  WATCHLIST: {
    text: "text-watch",
    border: "border-watch/30",
    bg: "bg-watch/[0.06]",
    fill: "from-watch/55 to-watch",
    label: "Worth a closer look",
  },
  HAZARDOUS: {
    text: "text-threat",
    border: "border-threat/35",
    bg: "bg-threat/[0.06]",
    fill: "from-threat/55 to-coral",
    label: "Review recommended",
  },
};

const HUMAN_TIER: Record<string, string> = {
  NOMINAL: "Nominal · likely benign",
  WATCHLIST: "Watchlist review",
  HAZARDOUS: "Potentially hazardous",
};

const ORBITAL_FALLBACK = {
  moid_au: 0.0229,
  eccentricity: 0.4478,
  perihelion_au: 0.962,
  inclination_deg: 8.38,
} as const;

function TierIcon({ tier }: { tier: string }) {
  if (tier === "HAZARDOUS") return <ShieldAlert size={18} />;
  if (tier === "WATCHLIST") return <AlertTriangle size={17} />;
  return <ShieldCheck size={18} />;
}

function formatFeatureValue(feature: string, value: number): string {
  if (feature === "absolute_magnitude_h") return `H ${value.toFixed(2)}`;
  if (feature === "diam_mean_km" || feature === "diam_spread_km") {
    return value < 0.01 ? `${(value * 1000).toFixed(1)} m` : `${value.toFixed(3)} km`;
  }
  if (feature === "miss_distance_au" || feature === "perihelion_au" || feature === "semi_major_axis_au" || feature === "aphelion_au") {
    return `${value.toFixed(3)} AU`;
  }
  if (feature === "moid_au") return `${value.toFixed(4)} AU`;
  if (feature === "log_miss_au" || feature === "log_miss_km" || feature === "log_diam_km" || feature === "log_moid_au") {
    return value.toFixed(3);
  }
  if (feature === "log_kinetic_energy_mt") return `${value.toFixed(2)} Mt`;
  if (feature === "rel_velocity_kps") return `${value.toFixed(1)} km/s`;
  if (feature === "velocity_to_lunar_dist") return value.toFixed(2);
  if (feature === "eccentricity") return value.toFixed(3);
  if (feature === "inclination_deg") return `${value.toFixed(1)}°`;
  if (feature === "orbital_period_y") return `${value.toFixed(2)} yr`;
  return value.toFixed(3);
}

interface SliderFieldProps {
  id: string;
  label: string;
  hint: string;
  value: number;
  displayValue: string;
  min: number;
  max: number;
  step: number;
  onChange: (value: number) => void;
  accent?: "cyan" | "red";
  minLabel: string;
  maxLabel: string;
}

function SliderField({
  id,
  label,
  hint,
  value,
  displayValue,
  min,
  max,
  step,
  onChange,
  accent = "cyan",
  minLabel,
  maxLabel,
}: SliderFieldProps) {
  return (
    <div>
      <div className="flex items-baseline justify-between gap-3">
        <label htmlFor={id} className="text-[12.5px] font-medium text-muted">
          {label} <span className="font-mono text-[10px] text-quiet">{hint}</span>
        </label>
        <output htmlFor={id} className={`font-mono text-[12px] font-medium tabular-nums ${accent === "red" ? "text-threat" : "text-cyber"}`}>
          {displayValue}
        </output>
      </div>
      <input
        id={id}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        className={`hud-range mt-1 ${accent === "red" ? "hud-range--red" : ""}`}
        aria-valuetext={displayValue}
      />
      <div className="flex justify-between text-[10px] text-quiet">
        <span>{minLabel}</span>
        <span>{maxLabel}</span>
      </div>
    </div>
  );
}

/**
 * Full-page Threat Console workspace.
 * Live: POST /predict + POST /explain on every debounced change once /health succeeds.
 * Offline: deterministic physics fallback labelled [SIMULATED_TELEMETRY].
 */
export function ThreatConsole({
  initialPreset = "hazardous",
  metrics,
  backendStatus,
  backendError,
  onRetryBackend,
}: ThreatConsoleProps) {
  const safeInitial = PRESETS[initialPreset] ? initialPreset : "hazardous";
  const [input, setInput] = useState<TelemetryInput>(() => PRESETS[safeInitial]?.input ?? DEFAULT_TELEMETRY);
  const [presetKey, setPresetKey] = useState<PresetKey | null>(safeInitial);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [explain, setExplain] = useState<ExplainResponse | null>(null);
  const [source, setSource] = useState<ResultSource>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [modelCardOpen, setModelCardOpen] = useState(false);
  const [activeApiUrl, setActiveApiUrl] = useState(API_URL);

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    setActiveApiUrl(getActiveApiUrl());
  }, []);

  useEffect(() => {
    const preset = PRESETS[initialPreset];
    if (preset) {
      setInput(preset.input);
      setPresetKey(preset.key);
    }
  }, [initialPreset]);

  const isLocalApi = /^https?:\/\/(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?(?:\/|$)/i.test(activeApiUrl);

  const orbitalDefaults = metrics.orbital_defaults ?? ORBITAL_FALLBACK;
  const moid = input.moid_au ?? orbitalDefaults.moid_au ?? ORBITAL_FALLBACK.moid_au;
  const eccentricity = input.eccentricity ?? orbitalDefaults.eccentricity ?? ORBITAL_FALLBACK.eccentricity;
  const perihelion = input.perihelion_au ?? orbitalDefaults.perihelion_au ?? ORBITAL_FALLBACK.perihelion_au;
  const inclination = input.inclination_deg ?? orbitalDefaults.inclination_deg ?? ORBITAL_FALLBACK.inclination_deg;

  const inputKey = [
    input.absolute_magnitude_h,
    input.diameter_mean_m,
    input.rel_vel_kps,
    input.miss_dist_au,
    moid,
    eccentricity,
    perihelion,
    inclination,
  ].join("|");

  const execute = useCallback(
    async (next: TelemetryInput, forceLive = false) => {
      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      // Avoid hammering a sleeping Render server concurrently while /health wakes it up.
      if (backendStatus === "loading" && !forceLive) {
        const simulated = simulateInference(next, metrics);
        setResult(simulated.prediction);
        setExplain(simulated.explanation);
        setSource("simulated");
        setLoading(false);
        return;
      }

      setLoading(true);
      setError(null);

      if (backendStatus === "offline" && !forceLive) {
        const simulated = simulateInference(next, metrics);
        setResult(simulated.prediction);
        setExplain(simulated.explanation);
        setSource("simulated");
        setLoading(false);
        return;
      }

      try {
        const [prediction, explanation] = await Promise.all([
          postPredict(next, controller.signal),
          postExplain(next, 10, controller.signal),
        ]);
        if (controller.signal.aborted) return;
        setResult(prediction);
        setExplain(explanation);
        setSource("live");
        setError(null);
      } catch (caught) {
        if (controller.signal.aborted) return;
        const simulated = simulateInference(next, metrics);
        setResult(simulated.prediction);
        setExplain(simulated.explanation);
        setSource("simulated");
        setError(caught instanceof Error ? caught.message : "Inference request failed");
      } finally {
        if (!controller.signal.aborted) setLoading(false);
      }
    },
    [backendStatus, metrics],
  );

  // Debounced auto-inference when telemetry or backend state updates.
  useEffect(() => {
    const timer = window.setTimeout(() => {
      void execute(input);
    }, 170);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [inputKey, backendStatus, metrics, execute]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const maxAbsShap = useMemo(() => {
    if (!explain) return 1;
    return Math.max(...explain.contributions.map((item) => Math.abs(item.shap_value)), 1e-6);
  }, [explain]);

  const updateField = (field: keyof TelemetryInput, value: number) => {
    setPresetKey(null);
    setInput((previous) => ({ ...previous, [field]: value }));
  };

  const applyPreset = (key: PresetKey) => {
    setInput(PRESETS[key].input);
    setPresetKey(key);
  };

  const onRetry = () => {
    if (running) return;
    setRunning(true);
    Promise.resolve(onRetryBackend()).finally(() => setRunning(false));
  };

  const threshold = result?.threshold_used ?? metrics.threshold;
  const watchlistThreshold = result?.watchlist_threshold ?? metrics.watchlist_threshold;
  const riskTier = result?.risk_tier ?? "NOMINAL";
  const tierStyle = TIER_STYLES[riskTier] ?? TIER_STYLES.NOMINAL;
  const probability = result?.probability ?? 0;
  const showSimulated = source === "simulated" || backendStatus !== "live";
  const calibratedLabel = metrics.calibrated ? "isotonic calibration" : "raw probabilities";
  const shapMarginProbability = explain
    ? sigmoid(explain.base_value + explain.contributions.reduce((total, item) => total + item.shap_value, 0))
    : 0;

  const statusMeta =
    backendStatus === "live"
      ? { dot: "bg-gate pulse-dot", text: "text-sage", label: "Live model" }
      : backendStatus === "loading"
        ? { dot: "bg-watch", text: "text-watch", label: "Waking API" }
        : { dot: "bg-cyber", text: "text-cyber", label: "Offline fallback" };

  return (
    <div className="relative min-h-screen bg-void text-ink">
      <div
        className="pointer-events-none fixed inset-0 z-0"
        aria-hidden="true"
        style={{
          background:
            "radial-gradient(ellipse 68% 50% at 15% 0%, rgba(125,211,252,0.08), transparent 65%), radial-gradient(ellipse 55% 45% at 88% 12%, rgba(248,113,113,0.05), transparent 65%)",
        }}
      />

      {/* Top console navigation */}
      <header className="sticky top-0 z-30 border-b border-line bg-[#0b0f17]/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-8">
          <div className="flex items-center gap-3">
            <Link
              href="/"
              className="inline-flex items-center gap-2 rounded-full border border-line bg-white/[0.03] px-3.5 py-1.5 text-[12px] font-medium text-muted transition-colors hover:border-line-strong hover:text-ink"
            >
              <ArrowLeft size={13} />
              Observatory
            </Link>
            <div className="hidden items-center gap-2.5 sm:flex">
              <span className="flex h-7 w-7 items-center justify-center rounded-full border border-line bg-white/[0.04] text-cyber">
                <Radar size={14} strokeWidth={1.6} />
              </span>
              <span className="font-display text-[14px] font-semibold tracking-[-0.01em] text-ink">
                CNEOS <span className="font-serif text-[16px] font-normal italic text-cyber">Threat Console</span>
              </span>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <span className="inline-flex items-center gap-2 rounded-full border border-line bg-black/20 px-3 py-1.5 text-[11px] font-medium">
              <span className={`h-1.5 w-1.5 rounded-full ${statusMeta.dot}`} />
              <span className={statusMeta.text}>{statusMeta.label}</span>
            </span>
            <button
              type="button"
              onClick={() => setModelCardOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-full border border-line bg-black/15 px-3.5 py-1.5 text-[12px] font-medium text-muted transition-colors hover:border-line-strong hover:text-ink"
            >
              <BookOpen size={13} />
              <span className="hidden sm:inline">Model card</span>
            </button>
          </div>
        </div>
      </header>

      <main className="relative z-10 mx-auto max-w-7xl px-4 py-8 sm:px-8 sm:py-10">
        {/* Console intro & status */}
        <div className="mb-8 flex flex-wrap items-end justify-between gap-4 border-b border-line pb-6">
          <div>
            <p className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[11px] font-medium text-cyber">
              <SlidersHorizontal size={12} />
              Real-time PHA inference &amp; TreeSHAP attribution
              <span className="text-quiet" aria-hidden="true">·</span>
              <span
                className={`rounded-full border px-2 py-0.5 font-mono text-[9.5px] tracking-[0.04em] ${
                  source === "live"
                    ? "border-gate/30 text-sage"
                    : backendStatus === "loading"
                      ? "border-cyber/30 text-cyber"
                      : "border-watch/30 text-watch"
                }`}
              >
                [{source === "live" ? "FASTAPI_LIVE" : backendStatus === "loading" ? "CONNECTING" : "SIMULATED_TELEMETRY"}]
              </span>
            </p>
            <h1 className="mt-2 font-display text-3xl font-medium leading-tight tracking-[-0.025em] text-ink sm:text-4xl">
              Threat <span className="font-serif text-[1.12em] font-normal italic text-cyber">console</span>
            </h1>
            <p className="mt-1.5 text-[13px] text-muted">
              {showSimulated
                ? "Showing local physics heuristic preview while FastAPI is offline or waking."
                : `${metrics.model_name} · ${calibratedLabel}`}{" "}
              · <span className="font-mono tabular-nums">{metrics.features.length}</span> features · τ*{" "}
              <span className="font-mono tabular-nums">{formatPercent(threshold, 2)}</span>
            </p>
          </div>

          <div className="rounded-xl border border-line bg-[#111722]/65 px-4 py-2.5 text-[11px] text-muted">
            <span className="font-mono text-gate">POST</span>{" "}
            <span className="font-mono text-ink">{activeApiUrl}/predict</span>
          </div>
        </div>

        {/* Status banners */}
        {backendStatus === "loading" && (
          <div className="mb-6 flex items-start gap-2.5 rounded-xl border border-cyber/25 bg-cyber/[0.05] px-4 py-3 text-[12px] text-muted">
            <RefreshCw size={14} className="mt-0.5 shrink-0 animate-spin text-cyber" />
            <span>
              {isLocalApi
                ? "Checking the local inference service"
                : "Waking the Render inference server (free-tier cold start can take up to 60s)"}
              {" "}at <span className="font-mono text-[11px] text-ink">{activeApiUrl}</span>. Preview below updates automatically once live.
            </span>
          </div>
        )}

        {backendStatus === "offline" && (
          <div className="mb-6 rounded-xl border border-watch/30 bg-watch/[0.06] p-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2 text-[12.5px] font-medium text-watch">
                <AlertTriangle size={15} />
                [SIMULATED_TELEMETRY] · Live inference API is offline
              </div>
              <button
                type="button"
                onClick={onRetry}
                disabled={running}
                className="inline-flex items-center gap-1.5 rounded-full border border-watch/40 bg-watch/10 px-3.5 py-1.5 text-[11.5px] font-medium text-watch transition-colors hover:bg-watch/20 disabled:cursor-wait disabled:opacity-60"
              >
                <RefreshCw size={12} className={running ? "animate-spin" : ""} />
                {running ? "Checking…" : "Retry API"}
              </button>
            </div>
            <p className="mt-1.5 text-[12px] leading-[1.6] text-muted">
              Predictions below use a transparent physics heuristic, not the trained XGBoost model. Hold-out metrics remain the real verified figures. Expected API:{" "}
              <span className="font-mono text-[11px] text-ink">{activeApiUrl}</span>.
            </p>
            {backendError && (
              <p className="mt-2 break-words rounded-lg bg-black/25 px-3 py-2 font-mono text-[10.5px] leading-[1.6] text-watch/90">
                {backendError}
              </p>
            )}
          </div>
        )}

        {backendStatus === "live" && source === "simulated" && error && (
          <div className="mb-6 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-watch/30 bg-watch/[0.06] px-4 py-3">
            <p className="text-[12px] leading-relaxed text-watch">[SIMULATED_TELEMETRY] {error}</p>
            <button
              type="button"
              onClick={() => void execute(input, true)}
              className="text-[12px] font-medium text-ink underline decoration-watch/50 underline-offset-4 hover:text-cyber"
            >
              Retry inference
            </button>
          </div>
        )}

        {/* Two-column workspace */}
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Left: Presets + Telemetry controls */}
          <section aria-label="Telemetry inputs" className="glass-panel rounded-2xl p-5 sm:p-6 lg:col-span-5">
            <div>
              <div className="flex items-center justify-between gap-2">
                <p className="text-[12px] font-medium text-ink">Tested presets</p>
                <span className="text-[10.5px] text-quiet">Verified against live API</span>
              </div>
              <div className="mt-2.5 grid grid-cols-1 gap-2 sm:grid-cols-3">
                {(Object.keys(PRESETS) as PresetKey[]).map((key) => {
                  const preset = PRESETS[key];
                  const active = presetKey === key;
                  const dot = key === "benign" ? "bg-cyber" : key === "watchlist" ? "bg-watch" : "bg-threat";
                  const activeClass =
                    key === "benign"
                      ? "border-cyber/45 bg-cyber/[0.07]"
                      : key === "watchlist"
                        ? "border-watch/45 bg-watch/[0.07]"
                        : "border-threat/45 bg-threat/[0.07]";
                  return (
                    <button
                      key={key}
                      type="button"
                      onClick={() => applyPreset(key)}
                      aria-pressed={active}
                      title={preset.note}
                      className={`flex flex-col items-start gap-1 rounded-xl border px-3 py-2.5 text-left transition-colors ${
                        active
                          ? activeClass
                          : "border-line bg-black/15 hover:border-line-strong hover:bg-white/[0.03]"
                      }`}
                    >
                      <span className="flex items-center gap-1.5 text-[12px] font-medium text-ink">
                        <span className={`h-1.5 w-1.5 rounded-full ${dot}`} />
                        {preset.label}
                      </span>
                      <span className="text-[10px] leading-snug text-quiet">{preset.note}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="mt-6 space-y-4 border-t border-line pt-5">
              <div className="flex items-baseline justify-between gap-2">
                <p className="text-[12px] font-medium text-ink">Close-approach telemetry</p>
                <span className="text-[10.5px] text-quiet">Required</span>
              </div>
              <SliderField
                id="h-magnitude"
                label="Absolute magnitude"
                hint="H"
                value={input.absolute_magnitude_h}
                displayValue={input.absolute_magnitude_h.toFixed(1)}
                min={TELEMETRY_BOUNDS.h.min}
                max={TELEMETRY_BOUNDS.h.max}
                step={TELEMETRY_BOUNDS.h.step}
                onChange={(value) => updateField("absolute_magnitude_h", value)}
                minLabel="10 · large"
                maxLabel="35 · tiny"
              />
              <SliderField
                id="mean-diameter"
                label="Mean diameter"
                hint="metres"
                value={input.diameter_mean_m}
                displayValue={`${input.diameter_mean_m.toLocaleString("en-US")} m`}
                min={TELEMETRY_BOUNDS.diameter.min}
                max={TELEMETRY_BOUNDS.diameter.max}
                step={TELEMETRY_BOUNDS.diameter.step}
                onChange={(value) => updateField("diameter_mean_m", value)}
                minLabel="5 m"
                maxLabel="3,000 m"
              />
              <SliderField
                id="rel-velocity"
                label="Relative velocity"
                hint="km/s"
                value={input.rel_vel_kps}
                displayValue={`${input.rel_vel_kps.toFixed(1)} km/s`}
                min={TELEMETRY_BOUNDS.velocity.min}
                max={TELEMETRY_BOUNDS.velocity.max}
                step={TELEMETRY_BOUNDS.velocity.step}
                onChange={(value) => updateField("rel_vel_kps", value)}
                minLabel="1 km/s"
                maxLabel="70 km/s"
              />
              <SliderField
                id="miss-distance"
                label="Miss distance"
                hint="AU"
                value={input.miss_dist_au}
                displayValue={`${input.miss_dist_au.toFixed(3)} AU`}
                min={TELEMETRY_BOUNDS.miss.min}
                max={TELEMETRY_BOUNDS.miss.max}
                step={TELEMETRY_BOUNDS.miss.step}
                onChange={(value) => updateField("miss_dist_au", value)}
                accent="red"
                minLabel="0.001 AU"
                maxLabel="0.400 AU"
              />
            </div>

            <div className="mt-6 space-y-4 border-t border-line pt-5">
              <div>
                <div className="flex items-baseline justify-between gap-2">
                  <p className="text-[12px] font-medium text-ink">JPL orbital elements</p>
                  <span className="text-[10.5px] text-quiet">Optional · median fallback</span>
                </div>
                <p className="mt-1 text-[11px] leading-relaxed text-quiet">
                  API imputes omitted orbital elements with locked training medians.
                </p>
              </div>
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <SliderField
                  id="moid-au"
                  label="Earth MOID"
                  hint="AU"
                  value={moid}
                  displayValue={`${moid.toFixed(3)} AU`}
                  min={TELEMETRY_BOUNDS.moid.min}
                  max={TELEMETRY_BOUNDS.moid.max}
                  step={TELEMETRY_BOUNDS.moid.step}
                  onChange={(value) => updateField("moid_au", value)}
                  minLabel="0.001 AU"
                  maxLabel="0.400 AU"
                />
                <SliderField
                  id="eccentricity"
                  label="Eccentricity"
                  hint="e"
                  value={eccentricity}
                  displayValue={eccentricity.toFixed(2)}
                  min={TELEMETRY_BOUNDS.eccentricity.min}
                  max={TELEMETRY_BOUNDS.eccentricity.max}
                  step={TELEMETRY_BOUNDS.eccentricity.step}
                  onChange={(value) => updateField("eccentricity", value)}
                  minLabel="0 · circular"
                  maxLabel="0.90"
                />
                <SliderField
                  id="perihelion-au"
                  label="Perihelion"
                  hint="q"
                  value={perihelion}
                  displayValue={`${perihelion.toFixed(2)} AU`}
                  min={TELEMETRY_BOUNDS.perihelion.min}
                  max={TELEMETRY_BOUNDS.perihelion.max}
                  step={TELEMETRY_BOUNDS.perihelion.step}
                  onChange={(value) => updateField("perihelion_au", value)}
                  minLabel="0.30 AU"
                  maxLabel="1.30 AU"
                />
                <SliderField
                  id="inclination-deg"
                  label="Inclination"
                  hint="i"
                  value={inclination}
                  displayValue={`${inclination.toFixed(1)}°`}
                  min={TELEMETRY_BOUNDS.inclination.min}
                  max={TELEMETRY_BOUNDS.inclination.max}
                  step={TELEMETRY_BOUNDS.inclination.step}
                  onChange={(value) => updateField("inclination_deg", value)}
                  minLabel="0°"
                  maxLabel="60°"
                />
              </div>
            </div>

            <button
              type="button"
              onClick={() => void execute(input, true)}
              disabled={loading}
              className="mt-6 flex w-full items-center justify-center gap-2 rounded-full bg-ink py-3 text-[13px] font-medium text-[#0b0f17] transition-colors hover:bg-white disabled:cursor-wait disabled:opacity-70"
            >
              <Activity size={14} className={loading ? "animate-pulse" : ""} />
              {loading ? "Scoring…" : "Run live classification"}
              {!loading && <ChevronRight size={14} />}
            </button>
          </section>

          {/* Right: Prediction + TreeSHAP attribution */}
          <section aria-label="Classification output" className="space-y-6 lg:col-span-7">
            {result && explain && (
              <div className={`rounded-2xl border ${tierStyle.border} ${tierStyle.bg} p-5 sm:p-6`}>
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className={`flex items-center gap-2 font-display text-xl font-medium leading-tight tracking-[-0.01em] ${tierStyle.text}`}>
                    <TierIcon tier={result.risk_tier} />
                    {HUMAN_TIER[result.risk_tier] ?? result.risk_tier}
                  </div>
                  <div className="text-right">
                    <span className="block font-mono text-[9.5px] tracking-[0.04em] text-quiet">
                      [{source === "live" ? "FASTAPI_LIVE" : "SIMULATED_TELEMETRY"}]
                    </span>
                    <span className="mt-1 inline-block rounded-md border border-line px-2 py-0.5 font-mono text-[9.5px] tracking-[0.02em] text-muted">
                      {result.tier}
                    </span>
                  </div>
                </div>

                <div className="mt-4 flex flex-wrap items-end justify-between gap-4">
                  <div>
                    <p className="font-mono text-5xl font-medium leading-none tracking-[-0.045em] text-ink tabular-nums sm:text-[3.5rem]">
                      {(probability * 100).toFixed(1)}
                      <span className="ml-1 font-mono text-xl font-normal text-quiet">%</span>
                    </p>
                    <p className="mt-2 text-[12px] text-muted">
                      {showSimulated ? "Simulated" : metrics.calibrated ? "Calibrated" : "Model"} hazard probability ·{" "}
                      <span className={tierStyle.text}>{tierStyle.label}</span>
                    </p>
                  </div>
                  <div className="text-right text-[10.5px] leading-relaxed text-quiet">
                    <p>
                      Risk tier <span className={`font-mono ${tierStyle.text}`}>{result.risk_tier}</span>
                    </p>
                    <p>
                      Hazardous flag <span className="font-mono text-muted">{String(result.isHazardous)}</span>
                    </p>
                    <p>
                      Model <span className="font-mono text-muted">{result.model_name}</span>
                    </p>
                  </div>
                </div>

                <div className="mt-8">
                  <div className="relative h-2 w-full rounded-full border border-line bg-black/25">
                    <div
                      className={`absolute inset-y-0 left-0 rounded-full bg-gradient-to-r ${tierStyle.fill}`}
                      style={{
                        width: `${Math.max(0, Math.min(100, probability * 100))}%`,
                        transition: "width 420ms cubic-bezier(0.16, 1, 0.3, 1)",
                      }}
                    />
                    <div
                      className="absolute -top-1 bottom-[-4px] w-px bg-watch/80"
                      style={{ left: `${watchlistThreshold * 100}%` }}
                      title={`Watchlist threshold ${formatPercent(watchlistThreshold, 2)}`}
                    />
                    <div
                      className="absolute -top-1.5 bottom-[-6px] w-[2px] rounded-full bg-ink"
                      style={{ left: `${threshold * 100}%` }}
                      title={`Decision threshold tau* = ${threshold}`}
                    />
                    <span
                      className="pointer-events-none absolute -top-6 whitespace-nowrap font-mono text-[9.5px] font-medium text-ink"
                      style={{ left: `max(0px, calc(${threshold * 100}% - 2px))` }}
                    >
                      τ* {formatPercent(threshold, 2)}
                    </span>
                  </div>
                  <div className="mt-3 flex flex-wrap items-center justify-between gap-x-4 gap-y-1.5 text-[10.5px] text-quiet">
                    <span className="flex items-center gap-1.5 text-watch">
                      <span className="h-2 w-px bg-watch" /> Watchlist ≥{" "}
                      <span className="font-mono tabular-nums">{formatPercent(watchlistThreshold, 2)}</span>
                    </span>
                    <span className="flex items-center gap-1.5 text-muted">
                      <span className="h-2 w-[2px] bg-ink" /> Hazardous ≥{" "}
                      <span className="font-mono tabular-nums">{formatPercent(threshold, 2)}</span>
                    </span>
                    <span className="font-mono">0–100%</span>
                  </div>
                </div>

                <div className="mt-4 border-t border-line pt-3">
                  <p className="text-[11px] text-quiet">Top drivers from /predict</p>
                  <div className="mt-2 space-y-1.5">
                    {result.topDrivers.map((driver) => (
                      <div key={driver.feature} className="flex justify-between gap-3 text-[12px]">
                        <span className="text-muted">{FEATURE_SHORT_LABELS[driver.feature] ?? driver.feature}</span>
                        <span className={`font-mono text-[11px] tabular-nums ${driver.direction === "increases_risk" ? "text-threat" : "text-cyber"}`}>
                          {driver.impact}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}

            <div className="glass-panel rounded-2xl p-5 sm:p-6">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div>
                  <h2 className="font-display text-lg font-medium tracking-[-0.01em] text-ink">
                    Why this score
                  </h2>
                  <p className="mt-0.5 text-[11px] text-quiet">
                    TreeSHAP attribution · all{" "}
                    <span className="font-mono text-muted">{explain ? explain.contributions.length : metrics.features.length}</span>{" "}
                    features · log-odds · POST /explain
                  </p>
                </div>
                <div className="text-right text-[10.5px] leading-relaxed text-quiet">
                  <p>
                    Base value <span className="font-mono text-ink tabular-nums">{explain ? explain.base_value.toFixed(4) : "—"}</span>
                  </p>
                  <p>
                    Output space <span className="text-muted">{explain?.output_space.replace("_", " ") ?? "log odds"}</span>
                  </p>
                </div>
              </div>

              {!explain ? (
                <div className="mt-4 space-y-3" aria-hidden="true">
                  {Array.from({ length: 6 }).map((_, index) => (
                    <div key={index} className="animate-pulse">
                      <div className="h-2.5 w-2/3 rounded-full bg-white/[0.07]" />
                      <div className="mt-1.5 h-1.5 w-full rounded-full bg-white/[0.05]" />
                    </div>
                  ))}
                </div>
              ) : (
                <>
                  <div className="mt-5 grid grid-cols-1 gap-x-6 gap-y-3 md:grid-cols-2">
                    {explain.contributions.map((item) => {
                      const positive = item.shap_value >= 0;
                      const width = Math.max(1.5, (Math.abs(item.shap_value) / maxAbsShap) * 100);
                      return (
                        <div key={item.feature}>
                          <div className="flex items-baseline justify-between gap-3">
                            <span className="min-w-0 text-[12px] text-muted">
                              <span className="block truncate text-ink/90">{FEATURE_LABELS[item.feature] ?? item.feature}</span>
                              <span className="mt-0.5 block font-mono text-[9.5px] text-quiet">
                                {item.feature} = {formatFeatureValue(item.feature, item.feature_value)}
                              </span>
                            </span>
                            <span className={`shrink-0 font-mono text-[11px] font-medium tabular-nums ${positive ? "text-threat" : "text-cyber"}`}>
                              {positive ? "+" : ""}
                              {item.shap_value.toFixed(3)}
                            </span>
                          </div>
                          <div className="relative mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-black/25">
                            <div className="absolute inset-y-0 left-1/2 w-px bg-white/15" />
                            {positive ? (
                              <div
                                className="absolute inset-y-0 left-1/2 rounded-full bg-gradient-to-r from-threat/40 to-coral"
                                style={{ width: `${width / 2}%`, transition: "width 380ms ease-out" }}
                              />
                            ) : (
                              <div
                                className="absolute inset-y-0 right-1/2 rounded-full bg-gradient-to-l from-cyber/35 to-cyber"
                                style={{ width: `${width / 2}%`, transition: "width 380ms ease-out" }}
                              />
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  <div className="mt-5 flex flex-wrap items-center justify-between gap-x-4 gap-y-1 border-t border-line pt-3 text-[10.5px] text-quiet">
                    <span className="flex items-center gap-1.5 text-threat">
                      <span className="h-1.5 w-3 rounded-full bg-coral/80" /> Raises risk
                    </span>
                    <span className="flex items-center gap-1.5 text-cyber">
                      <span className="h-1.5 w-3 rounded-full bg-cyber/80" /> Lowers risk
                    </span>
                    <span>
                      sigmoid(base + sum) ={" "}
                      <span className="font-mono text-ink tabular-nums">{(shapMarginProbability * 100).toFixed(1)}%</span>
                      <span className="text-quiet"> (model margin)</span>
                    </span>
                  </div>
                </>
              )}
            </div>

            <p className="text-center text-[11px] leading-relaxed text-quiet">
              {showSimulated
                ? "Preview uses a transparent physics heuristic while offline. Not the trained model."
                : "Live calibrated XGBoost model with TreeSHAP and locked decision threshold τ*."}{" "}
              Decision support only.
            </p>
          </section>
        </div>
      </main>

      <InfoModal
        open={modelCardOpen}
        initialTab="methodology"
        metrics={metrics}
        onClose={() => setModelCardOpen(false)}
      />
    </div>
  );
}
