"use client";

import Link from "next/link";
import { useEffect, useRef, useState, type RefObject } from "react";
import {
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  Crosshair,
  Github,
  MoveDown,
  ShieldAlert,
} from "lucide-react";
import type { BackendStatus } from "@/components/dom/HudNavbar";
import type { ModelMetrics } from "@/utils/api";
import { API_URL, getActiveApiUrl, REPO_URL } from "@/utils/api";
import { FEATURE_LABELS } from "@/utils/presets";
import { formatCount, formatPercent } from "@/utils/math";
import { scrollToAct } from "@/components/dom/SmoothScroll";
import { TextScramble } from "@/components/dom/TextScramble";
import { InfoModal, type InfoTab } from "@/components/dom/InfoModal";

interface ScrollSectionsProps {
  metrics: ModelMetrics;
  backendStatus: BackendStatus;
}

function useActInView<T extends HTMLElement>(): [RefObject<T>, boolean] {
  const ref = useRef<T>(null);
  const [inView, setInView] = useState(false);

  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    if (typeof IntersectionObserver === "undefined") {
      setInView(true);
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) setInView(true);
        });
      },
      { threshold: 0.28 },
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  return [ref, inView];
}

const HEADING_CLASS =
  "font-display text-[clamp(2.25rem,4.6vw,4.15rem)] font-medium leading-[1.0] tracking-[-0.025em] text-ink";
const HEADING_SECONDARY = "font-display text-[clamp(2.1rem,4.3vw,3.9rem)] font-medium leading-[1.0] tracking-[-0.025em] text-ink";
const HEADING_ACCENT = "mt-0.5 block font-serif text-[1.14em] font-normal italic leading-[0.95]";

function MetricCell({
  label,
  value,
  sub,
  tone = "default",
}: {
  label: string;
  value: string;
  sub?: string;
  tone?: "default" | "cyan" | "gate" | "amber" | "threat";
}) {
  const toneClass =
    tone === "cyan"
      ? "text-cyber"
      : tone === "gate"
        ? "text-gate"
        : tone === "amber"
          ? "text-watch"
          : tone === "threat"
            ? "text-threat"
            : "text-ink";
  return (
    <div className="rounded-xl border border-line bg-[#111722]/55 p-3 backdrop-blur-sm">
      <p className="text-[10px] font-medium uppercase tracking-[0.12em] text-quiet">{label}</p>
      <p className={`mt-1.5 font-mono text-[19px] font-medium leading-none tracking-[-0.01em] tabular-nums ${toneClass}`}>
        {value}
      </p>
      {sub && <p className="mt-1.5 text-[10.5px] leading-snug text-quiet">{sub}</p>}
    </div>
  );
}

const V1_V2_SUMMARY = [
  { label: "Recall (floor ≥ 98%)", v1: "98.67%", v2: "99.20%" },
  { label: "F2 score (β = 2)", v1: "0.7508", v2: "0.9746" },
  { label: "PR-AUC", v1: "0.6407", v2: "0.9958" },
  { label: "Precision", v1: "38.38%", v2: "91.06%" },
  { label: "False negatives (of 750)", v1: "10", v2: "6" },
  { label: "False positives (of 11,798)", v1: "1,188", v2: "73" },
] as const;

export function ScrollSections({ metrics, backendStatus }: ScrollSectionsProps) {
  const [infoPanel, setInfoPanel] = useState<InfoTab | null>(null);
  const [activeApiUrl, setActiveApiUrl] = useState(API_URL);
  const closeInfo = () => setInfoPanel(null);

  useEffect(() => {
    setActiveApiUrl(getActiveApiUrl());
  }, []);

  const test = metrics.test;
  const dataset = metrics.dataset;
  const topFeatures = metrics.shap.top_features;
  const maxShap = Math.max(...topFeatures.map((feature) => Math.abs(feature.mean_abs_shap)), 1e-6);
  const selectedRow = metrics.cv_summary?.find((row) => row.model === metrics.model_name);
  const modelLabel = metrics.model_name === "xgboost" ? "XGBoost" : metrics.model_name;
  const isLive = backendStatus === "live";

  const [heroRef, heroInView] = useActInView<HTMLDivElement>();
  const [act2Ref, act2InView] = useActInView<HTMLDivElement>();
  const [act3Ref, act3InView] = useActInView<HTMLDivElement>();
  const [act4Ref, act4InView] = useActInView<HTMLDivElement>();

  const cardClass =
    "group glass-panel pointer-events-auto flex w-full flex-col justify-between gap-3 rounded-2xl p-4 text-left transition-all duration-300 hover:-translate-y-0.5 hover:border-cyber/30 hover:bg-white/[0.02] sm:gap-5 sm:p-5";

  return (
    <main id="scroll-container" className="relative z-10 w-full">
      <div className="film-grain pointer-events-none fixed inset-0 z-[1]" aria-hidden="true" />

      {/* ============================== ACT 01 ============================== */}
      <section id="act-01" aria-label="Act 01: Orbital neighborhood" className="relative min-h-[137.5vh]">
        <div className="flex min-h-screen items-center py-20 md:sticky md:top-0 md:pb-16 md:pt-24">
          <div className="mx-auto w-full max-w-[1500px] px-5 sm:px-10 lg:px-16">
            <div ref={heroRef} className="copy-scrim pointer-events-auto max-w-4xl">
              <div className="mb-5 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11.5px] font-medium text-muted">
                <span className="inline-flex items-center gap-2">
                  <span className="h-1.5 w-1.5 rounded-full bg-cyber" aria-hidden="true" />
                  NASA/JPL CNEOS
                </span>
                <span className="text-quiet" aria-hidden="true">·</span>
                <span>Close approaches, 2000–2026</span>
              </div>

              <h1 className={HEADING_CLASS}>
                <TextScramble text="Planetary defense" active={heroInView} className="block" />
                <span className={`${HEADING_ACCENT} text-cyber`}>
                  <TextScramble text="intelligence" active={heroInView} />
                </span>
              </h1>

              <p className="mt-5 max-w-[54ch] text-[14.5px] leading-[1.68] text-muted sm:text-[15.5px]">
                A recall-first classifier for Potentially Hazardous Asteroids. It pairs four close-approach
                measurements with JPL orbital elements, trained on{" "}
                <span className="font-mono text-[0.93em] text-ink">{formatCount(dataset.rows)}</span> real close
                approaches from{" "}
                <span className="font-mono text-[0.93em] text-ink">{formatCount(dataset.unique_asteroids)}</span>{" "}
                asteroids using {modelLabel}{metrics.calibrated ? " with isotonic calibration" : " with raw probabilities"}.
              </p>

              <div className="mt-7 flex flex-wrap items-center gap-3">
                <Link
                  href="/console?preset=hazardous"
                  className="group inline-flex items-center gap-2 rounded-full bg-ink px-5 py-3 text-[13px] font-medium text-[#0b0f17] transition-colors hover:bg-white"
                >
                  Open threat console
                  <ArrowRight size={14} className="transition-transform group-hover:translate-x-0.5" />
                </Link>
                <button
                  type="button"
                  onClick={() => setInfoPanel("methodology")}
                  className="inline-flex items-center gap-2 rounded-full border border-line-strong bg-[#111722]/55 px-5 py-3 text-[13px] font-medium text-ink backdrop-blur-sm transition-colors hover:border-cyber/40 hover:bg-[#111722]/80"
                >
                  <BookOpen size={14} className="text-muted" />
                  View methodology
                </button>
              </div>

              <div className="mt-8 grid max-w-2xl grid-cols-1 gap-x-8 gap-y-5 border-t border-line pt-5 sm:grid-cols-3">
                <div>
                  <p className="text-[10px] font-medium uppercase tracking-[0.12em] text-cyber">NASA / JPL CNEOS</p>
                  <p className="mt-1.5 text-[13px] leading-snug text-ink">
                    <span className="font-mono text-[12.5px] tabular-nums">{formatCount(dataset.rows)}</span> close approaches
                  </p>
                  <p className="mt-0.5 text-[11.5px] leading-snug text-quiet">
                    <span className="font-mono tabular-nums">{formatCount(dataset.unique_asteroids)}</span> asteroids ·{" "}
                    <span className="font-mono tabular-nums">{formatPercent(dataset.positive_rate_rows, 2)}</span> PHA
                  </p>
                </div>
                <div>
                  <p className="text-[10px] font-medium uppercase tracking-[0.12em] text-gate">
                    Recall floor ≥ {formatPercent(metrics.recall_floor, 0)}
                  </p>
                  <p className="mt-1.5 text-[13px] leading-snug text-ink">
                    <span className="font-mono text-[12.5px] tabular-nums">{formatPercent(test.recall, 2)}</span> on hold-out
                  </p>
                  <p className="mt-0.5 text-[11.5px] leading-snug text-quiet">
                    <span className="font-mono tabular-nums">{test.true_positives}</span> TP ·{" "}
                    <span className="font-mono tabular-nums">{test.false_negatives}</span> missed of{" "}
                    <span className="font-mono tabular-nums">{test.positives}</span> PHAs
                  </p>
                </div>
                <div>
                  <p className="text-[10px] font-medium uppercase tracking-[0.12em] text-watch">Grouped 5-fold CV</p>
                  <p className="mt-1.5 text-[13px] leading-snug text-ink">Held out by asteroid</p>
                  <p className="mt-0.5 text-[11.5px] leading-snug text-quiet">
                    zero overlap · hold-out read once
                  </p>
                </div>
              </div>

              <div className="mt-5 flex flex-wrap items-center gap-x-3 gap-y-2 text-[11px] text-quiet">
                <span className="inline-flex items-center gap-2">
                  <span className={`h-1.5 w-1.5 rounded-full ${isLive ? "bg-gate pulse-dot" : "bg-watch"}`} />
                  {isLive ? "Metrics from live API" : "Metrics: locked holdout fallback"}
                </span>
                <span aria-hidden="true">·</span>
                <span>
                  <span className="font-mono tabular-nums">{metrics.features.length}</span> features
                </span>
                <span aria-hidden="true">·</span>
                <span>Scroll-linked 3D stage</span>
              </div>
            </div>
          </div>

          <button
            type="button"
            onClick={() => scrollToAct(1)}
            aria-label="Scroll to the threshold section"
            className="pointer-events-auto absolute bottom-20 left-1/2 hidden -translate-x-1/2 flex-col items-center gap-1.5 rounded-full px-4 py-2 text-[11px] font-medium text-quiet transition-colors hover:text-cyber md:flex"
          >
            Explore the story
            <MoveDown size={14} className="animate-bounce" />
          </button>
        </div>
      </section>

      {/* ============================== ACT 02 ============================== */}
      <section id="act-02-threshold" aria-label="Act 02: The 0.05 AU boundary" className="relative min-h-[137.5vh]">
        <div className="flex min-h-screen items-center py-20 md:sticky md:top-0 md:pb-16 md:pt-24">
          <div className="mx-auto flex w-full max-w-[1500px] px-5 sm:px-10 lg:px-16 md:justify-end">
            <div ref={act2Ref} className="copy-scrim copy-scrim--right pointer-events-auto w-full max-w-2xl">
              <p className="flex items-center gap-2.5 text-[11.5px] font-medium text-watch">
                <span className="h-1.5 w-1.5 rounded-full bg-watch" aria-hidden="true" />
                The 0.05 AU boundary
                <span className="text-quiet" aria-hidden="true">·</span>
                <span className="text-muted">why a miss matters more than a false alarm</span>
              </p>

              <h2 className={`${HEADING_CLASS} mt-4`}>
                <TextScramble text="A missed threat" active={act2InView} className="block" />
                <span className={`${HEADING_ACCENT} text-threat`}>
                  <TextScramble text="is catastrophic." active={act2InView} />
                </span>
              </h2>

              <p className="mt-5 max-w-[54ch] text-[14px] leading-[1.68] text-muted">
                A false alarm costs a review. A missed hazardous asteroid can cost a city. The model is tuned to
                maximize F2 (β = {metrics.fbeta.toFixed(0)}) while holding validation recall above{" "}
                {formatPercent(metrics.recall_floor, 0)}.
              </p>

              <div className="mt-6 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                <MetricCell
                  label="Hold-out recall"
                  value={formatPercent(test.recall, 2)}
                  sub={`${test.true_positives} TP · ${test.false_negatives} missed`}
                  tone="threat"
                />
                <MetricCell label="F2 score" value={test.f2.toFixed(4)} sub={`β = ${metrics.fbeta.toFixed(0)}`} tone="cyan" />
                <MetricCell
                  label="Decision threshold"
                  value={formatPercent(metrics.threshold, 2)}
                  sub="Tuned on validation"
                  tone="amber"
                />
                <MetricCell
                  label="Missed PHAs"
                  value={String(test.false_negatives)}
                  sub={`of ${test.positives} hold-out PHAs`}
                  tone="threat"
                />
              </div>

              <div className="glass-panel mt-4 rounded-2xl p-4">
                <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
                  <p className="text-[11.5px] font-medium text-muted">
                    Recall against the {formatPercent(metrics.recall_floor, 0)} floor
                    <span className="text-quiet"> · {formatCount(test.support)} hold-out rows</span>
                  </p>
                  <span className="font-mono text-[11px] tabular-nums text-sage">
                    {formatPercent(test.recall, 2)} · +{formatPercent(test.recall - metrics.recall_floor, 2)} above floor
                  </span>
                </div>
                <div className="relative mt-3 h-1.5 w-full overflow-hidden rounded-full bg-white/[0.07]">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-gate/70 to-sage"
                    style={{ width: `${Math.min(100, test.recall * 100)}%` }}
                  />
                </div>
                <div className="relative mt-2 h-3 font-mono text-[9px] tracking-[0.04em] text-quiet">
                  <span className="absolute left-0">0%</span>
                  <span
                    className="absolute -translate-x-full pr-1 text-ink"
                    style={{ left: `${metrics.recall_floor * 100}%` }}
                  >
                    FLOOR {formatPercent(metrics.recall_floor, 0)}
                  </span>
                </div>

                <div className="mt-3 grid grid-cols-2 gap-x-5 gap-y-2 border-t border-line pt-3 text-[11.5px]">
                  <div className="flex justify-between gap-2 text-quiet">
                    <span>PR-AUC</span>
                    <span className="font-mono text-ink tabular-nums">{test.pr_auc.toFixed(4)}</span>
                  </div>
                  <div className="flex justify-between gap-2 text-quiet">
                    <span>Precision</span>
                    <span className="font-mono text-ink tabular-nums">{test.precision.toFixed(4)}</span>
                  </div>
                  <div className="flex justify-between gap-2 text-quiet">
                    <span>ROC-AUC</span>
                    <span className="font-mono text-ink tabular-nums">{test.roc_auc.toFixed(4)}</span>
                  </div>
                  <div className="flex justify-between gap-2 text-quiet">
                    <span>Watchlist line</span>
                    <span className="font-mono text-watch tabular-nums">{formatPercent(metrics.watchlist_threshold, 2)}</span>
                  </div>
                </div>
              </div>

              <div className="glass-panel mt-3 overflow-hidden rounded-2xl">
                <div className="flex items-center justify-between border-b border-line bg-black/15 px-4 py-2.5">
                  <span className="text-[11px] font-medium text-muted">
                    v1 telemetry (10 features) vs. v2 + JPL orbital (18 features)
                  </span>
                  <span className="font-mono text-[9.5px] uppercase tracking-[0.08em] text-sage">Locked hold-out</span>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full border-collapse text-left text-[11.5px]">
                    <thead>
                      <tr className="border-b border-line text-[9.5px] uppercase tracking-[0.08em] text-quiet">
                        <th className="px-4 py-2 font-medium">Metric</th>
                        <th className="px-4 py-2 text-right font-medium">v1 baseline</th>
                        <th className="px-4 py-2 text-right font-medium text-cyber">v2 orbital</th>
                      </tr>
                    </thead>
                    <tbody>
                      {V1_V2_SUMMARY.map((row) => (
                        <tr key={row.label} className="border-b border-line/70 last:border-0">
                          <td className="px-4 py-1.5 text-muted">{row.label}</td>
                          <td className="px-4 py-1.5 text-right font-mono text-quiet tabular-nums">{row.v1}</td>
                          <td className="px-4 py-1.5 text-right font-mono font-medium text-ink tabular-nums">{row.v2}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="mt-5 flex flex-wrap items-center gap-x-5 gap-y-2 text-[11.5px] font-medium">
                <span className="inline-flex items-center gap-2 text-watch">
                  <span className="h-1.5 w-1.5 rotate-45 bg-watch" aria-hidden="true" />
                  PHA rule: MOID ≤ 0.05 AU (19.5 lunar distances)
                </span>
                <span className="inline-flex items-center gap-2 text-sage">
                  <ShieldAlert size={13} />
                  Training stops below 95% recall
                </span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ============================== ACT 03 ============================== */}
      <section id="act-03-shap" aria-label="Act 03: Reading the model" className="relative min-h-[137.5vh]">
        <div className="flex min-h-screen items-center py-20 md:sticky md:top-0 md:pb-16 md:pt-24">
          <div className="mx-auto w-full max-w-[1500px] px-5 sm:px-10 lg:px-16">
            <div ref={act3Ref} className="copy-scrim pointer-events-auto w-full max-w-4xl">
              <p className="flex items-center gap-2.5 text-[11.5px] font-medium text-cyber">
                <span className="h-1.5 w-1.5 rounded-full bg-cyber" aria-hidden="true" />
                Explainability
                <span className="text-quiet" aria-hidden="true">·</span>
                <span className="text-muted">what moves the score, feature by feature</span>
              </p>

              <h2 className={`${HEADING_SECONDARY} mt-4`}>
                <TextScramble text="Not a black box." active={act3InView} className="block" />
                <span className={`${HEADING_ACCENT} text-cyber`}>
                  <TextScramble text="A decoded trajectory." active={act3InView} />
                </span>
              </h2>

              <p className="mt-5 max-w-[54ch] text-[14px] leading-[1.68] text-muted">
                Kinetic energy, velocity, magnitude, miss distance and orbital geometry are separated with TreeSHAP.
                Every prediction returns a signed log-odds contribution for each of the{" "}
                <span className="font-mono text-[0.93em] text-ink">{metrics.features.length}</span> features, plus a
                base value.
              </p>

              <div className="glass-panel mt-5 rounded-2xl p-4">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <p className="text-[11.5px] font-medium text-muted">What drives the model</p>
                  <span className="font-mono text-[10px] tracking-[0.06em] text-quiet">Mean |SHAP| · log-odds</span>
                </div>

                <div className="mt-3.5 space-y-2">
                  {topFeatures.map((feature, index) => (
                    <div key={feature.feature}>
                      <div className="flex items-baseline justify-between gap-3 text-[11.5px]">
                        <span className={index === 0 ? "font-medium text-ink" : "text-muted"}>
                          <span className="mr-2.5 font-mono text-[10px] text-quiet">{String(feature.rank).padStart(2, "0")}</span>
                          {FEATURE_LABELS[feature.feature] ?? feature.feature}
                        </span>
                        <span className="font-mono text-[11px] tabular-nums text-cyber">{feature.mean_abs_shap.toFixed(3)}</span>
                      </div>
                      <div className="mt-1.5 h-1 w-full overflow-hidden rounded-full bg-white/[0.06]">
                        <div
                          className={`h-full rounded-full ${
                            index === 0
                              ? "bg-gradient-to-r from-watch/70 to-coral"
                              : "bg-gradient-to-r from-cyber/35 to-cyber/80"
                          }`}
                          style={{ width: `${Math.max(3, (Math.abs(feature.mean_abs_shap) / maxShap) * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>

                <div className="mt-3 flex flex-wrap items-center justify-between gap-x-5 gap-y-1 border-t border-line pt-3 text-[10.5px] text-quiet">
                  <span>
                    Base value <span className="font-mono text-ink tabular-nums">{metrics.shap.base_value.toFixed(4)}</span>
                  </span>
                  <span>
                    Additivity error{" "}
                    <span className="font-mono text-sage tabular-nums">
                      {metrics.shap.additivity_max_abs_error !== undefined
                        ? metrics.shap.additivity_max_abs_error.toExponential(1)
                        : "n/a"}
                    </span>
                  </span>
                  <span>
                    Grouped-CV PR-AUC{" "}
                    <span className="font-mono text-ink tabular-nums">{selectedRow ? selectedRow.oof_pr_auc.toFixed(4) : "—"}</span>
                  </span>
                </div>
              </div>

              <div className="mt-2.5 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                <MetricCell label="PR-AUC" value={test.pr_auc.toFixed(4)} sub="Hold-out" tone="cyan" />
                <MetricCell label="Precision" value={test.precision.toFixed(4)} sub="Hold-out" />
                <MetricCell label="ROC-AUC" value={test.roc_auc.toFixed(4)} sub="Hold-out" />
                <MetricCell label="ECE · 15 bins" value={metrics.test_ece.toFixed(4)} sub="Calibrated" tone="gate" />
              </div>

              <div className="mt-4 flex flex-wrap items-center gap-x-4 gap-y-1.5 text-[11.5px] text-muted">
                <span>
                  Threshold <span className="font-mono text-watch tabular-nums">{formatPercent(metrics.threshold, 2)}</span>
                </span>
                <span className="text-quiet" aria-hidden="true">·</span>
                <span>{metrics.calibrated ? "Isotonic calibration" : "Raw model probabilities"}</span>
                <span className="text-quiet" aria-hidden="true">·</span>
                <span>
                  F<sub>β</sub> with β = <span className="font-mono text-ink">{metrics.fbeta.toFixed(0)}</span>
                </span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ============================== ACT 04 ============================== */}
      <section id="act-04-console" aria-label="Act 04: Live inference" className="relative min-h-[120vh]">
        <div className="sticky top-0 flex min-h-screen items-center py-16 sm:py-20 md:py-24">
          <div ref={act4Ref} className="copy-scrim copy-scrim--center pointer-events-auto mx-auto w-full max-w-5xl px-5 text-center sm:px-10">
            <p className="flex items-center justify-center gap-2.5 text-[11.5px] font-medium text-cyber">
              <span className="h-1.5 w-1.5 rounded-full bg-cyber" aria-hidden="true" />
              Live inference
              <span className="text-quiet" aria-hidden="true">·</span>
              <span className="text-muted">from four measurements to a calibrated probability</span>
            </p>

            <h2 className={`${HEADING_CLASS} mt-4`}>
              <TextScramble text="Run the" active={act4InView} className="block" />
              <span className={`${HEADING_ACCENT} text-cyber`}>
                <TextScramble text="threat console." active={act4InView} />
              </span>
            </h2>

            <p className="mx-auto mt-4 max-w-[54ch] text-[14px] leading-[1.68] text-muted sm:mt-5">
              Send four close-approach values and optional JPL orbital elements to the FastAPI model. You get a
              calibrated hazard probability, a routing tier and all{" "}
              <span className="font-mono text-[0.93em] text-ink">{metrics.features.length}</span> TreeSHAP
              contributions.{" "}
              <span className="hidden sm:inline">
                If the API is offline, the console switches to a clearly labelled simulated fallback.
              </span>
            </p>

            <div className="mx-auto mt-6 grid max-w-4xl gap-2.5 text-left sm:mt-8 sm:grid-cols-3 sm:gap-3">
              <Link href="/console?preset=hazardous" className={cardClass}>
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10.5px] font-medium uppercase tracking-[0.12em] text-cyber">Run</span>
                    <Crosshair size={16} className="text-cyber" />
                  </div>
                  <h3 className="mt-2 font-display text-lg font-medium tracking-[-0.01em] text-ink sm:mt-3">
                    Test a close approach
                  </h3>
                  <p className="mt-1.5 hidden text-[12.5px] leading-[1.6] text-muted sm:block">
                    Dedicated full-page console with close-approach &amp; orbital sliders and three verified presets.
                  </p>
                </div>
                <span className="flex items-center gap-1.5 text-[12px] font-medium text-cyber">
                  Open console <ArrowUpRight size={13} />
                </span>
              </Link>

              <button type="button" onClick={() => setInfoPanel("methodology")} className={cardClass}>
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10.5px] font-medium uppercase tracking-[0.12em] text-sage">Verify</span>
                    <BookOpen size={16} className="text-sage" />
                  </div>
                  <h3 className="mt-2 font-display text-lg font-medium tracking-[-0.01em] text-ink sm:mt-3">
                    Read the methodology
                  </h3>
                  <p className="mt-1.5 hidden text-[12.5px] leading-[1.6] text-muted sm:block">
                    Splits, grouped cross-validation, Optuna tuning, isotonic calibration and the threshold rule.
                  </p>
                </div>
                <span className="flex items-center gap-1.5 text-[12px] font-medium text-sage">
                  Model card <ArrowUpRight size={13} />
                </span>
              </button>

              {REPO_URL ? (
                <a href={REPO_URL} target="_blank" rel="noreferrer noopener" className={cardClass}>
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[10.5px] font-medium uppercase tracking-[0.12em] text-watch">Browse</span>
                      <Github size={16} className="text-watch" />
                    </div>
                    <h3 className="mt-2 font-display text-lg font-medium tracking-[-0.01em] text-ink sm:mt-3">
                      Explore the repository
                    </h3>
                    <p className="mt-1.5 hidden text-[12.5px] leading-[1.6] text-muted sm:block">
                      Pipeline source, saved artifacts, evaluation reports and this frontend.
                    </p>
                  </div>
                  <span className="flex items-center gap-1.5 text-[12px] font-medium text-watch">
                    Open GitHub <ArrowUpRight size={13} />
                  </span>
                </a>
              ) : (
                <button type="button" onClick={() => setInfoPanel("repository")} className={cardClass}>
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[10.5px] font-medium uppercase tracking-[0.12em] text-watch">Browse</span>
                      <Github size={16} className="text-watch" />
                    </div>
                    <h3 className="mt-2 font-display text-lg font-medium tracking-[-0.01em] text-ink sm:mt-3">
                      Explore the repository
                    </h3>
                    <p className="mt-1.5 hidden text-[12.5px] leading-[1.6] text-muted sm:block">
                      Layout, saved artifacts and run commands. Set NEXT_PUBLIC_REPO_URL to link the remote.
                    </p>
                  </div>
                  <span className="flex items-center gap-1.5 text-[12px] font-medium text-watch">
                    Repository notes <ArrowUpRight size={13} />
                  </span>
                </button>
              )}
            </div>

            <div className="mt-5 inline-flex flex-wrap items-center justify-center gap-x-3 gap-y-1 rounded-full border border-line bg-[#111722]/70 px-4 py-2 text-[11px] text-quiet backdrop-blur-sm sm:mt-7">
              <span className="font-mono text-gate">POST</span>
              <span className="font-mono text-muted">{activeApiUrl}/predict</span>
              <span aria-hidden="true">·</span>
              <span>
                Threshold <span className="font-mono text-ink tabular-nums">{formatPercent(metrics.threshold, 2)}</span>
              </span>
              <span aria-hidden="true">·</span>
              <span className={isLive ? "text-sage" : "text-watch"}>{isLive ? "Connected" : "Fallback ready"}</span>
            </div>
          </div>
        </div>
      </section>

      {/* ============================== COLOPHON ============================== */}
      <footer
        aria-label="Observatory colophon"
        className="pointer-events-auto relative z-10 border-t border-line bg-[#0b0f17]/90 pb-24 pt-12 backdrop-blur-md"
      >
        <div className="mx-auto grid max-w-[1500px] gap-8 px-5 sm:px-10 md:grid-cols-12 lg:px-16">
          <div className="md:col-span-6">
            <p className="eyebrow text-cyber">Colophon · CNEOS Observatory</p>
            <p className="mt-2 font-display text-lg font-medium tracking-[-0.01em] text-ink">
              Asteroid Threat Classifier · Model v2 ({modelLabel})
            </p>
            <p className="mt-2 max-w-[58ch] text-[12.5px] leading-[1.68] text-muted">
              Trained on {formatCount(dataset.rows)} Earth close-approach rows across{" "}
              {formatCount(dataset.unique_asteroids)} near-Earth asteroids ({dataset.date_min ?? "2000-01-01"} to{" "}
              {dataset.date_max ?? "2026-12-30"}) from NASA/JPL CNEOS CAD and SBDB. Decision-support research prototype;
              not an official planetary defense warning system.
            </p>
          </div>
          <div className="flex flex-col gap-2 text-[12.5px] md:col-span-3">
            <p className="eyebrow text-quiet">Navigation</p>
            <Link href="/console" className="text-muted transition-colors hover:text-ink">
              Threat console (/console)
            </Link>
            <button
              type="button"
              onClick={() => setInfoPanel("methodology")}
              className="text-left text-muted transition-colors hover:text-ink"
            >
              Model card &amp; v1/v2 audit
            </button>
            {REPO_URL && (
              <a
                href={REPO_URL}
                target="_blank"
                rel="noreferrer noopener"
                className="text-muted transition-colors hover:text-ink"
              >
                Source repository
              </a>
            )}
          </div>
          <div className="flex flex-col gap-1.5 text-[12px] text-quiet md:col-span-3">
            <p className="eyebrow text-quiet">Verified Hold-out</p>
            <p>
              Recall <span className="font-mono text-ink tabular-nums">{formatPercent(test.recall, 2)}</span> · PR-AUC{" "}
              <span className="font-mono text-ink tabular-nums">{test.pr_auc.toFixed(4)}</span>
            </p>
            <p>
              ECE <span className="font-mono text-ink tabular-nums">{metrics.test_ece.toFixed(4)}</span> · τ*{" "}
              <span className="font-mono text-ink tabular-nums">{formatPercent(metrics.threshold, 2)}</span>
            </p>
            <p className="mt-1 font-mono text-[10.5px] text-quiet">API {activeApiUrl}</p>
          </div>
        </div>
      </footer>

      <InfoModal
        open={infoPanel !== null}
        initialTab={infoPanel ?? "methodology"}
        metrics={metrics}
        onClose={closeInfo}
      />
    </main>
  );
}
