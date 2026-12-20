"use client";

import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { BookOpen, GitBranch, ShieldCheck, X } from "lucide-react";
import type { ModelMetrics } from "@/utils/api";
import { REPO_URL } from "@/utils/api";
import { formatCount, formatPercent } from "@/utils/math";

export type InfoTab = "methodology" | "repository";

interface InfoModalProps {
  open: boolean;
  initialTab: InfoTab;
  metrics: ModelMetrics;
  onClose: () => void;
}

const PIPELINE_ROWS: Array<{ label: string; value: string }> = [
  { label: "configs/config.yaml", value: "seed 42, paths, CV, tuning and threshold rules" },
  { label: "src/ingest_neows.py", value: "NeoWs feed/browse + JPL CAD/SBDB ingestion, cache, retries" },
  { label: "src/features.py", value: "schema gate, physics and orbital features, EDA summary" },
  { label: "src/split_data.py", value: "grouped stratified split by neo_reference_id, overlap assertions" },
  { label: "src/train.py", value: "Optuna tuning, grouped CV, calibration, v2 safety gate, locked test" },
  { label: "src/evaluate.py", value: "metrics, threshold tuning, calibration, plots, reports" },
  { label: "src/explain.py", value: "global + local TreeSHAP, explainer bundle" },
  { label: "src/api/", value: "FastAPI: /health, /model/metrics, /predict, /predict/batch, /explain" },
  { label: "models/", value: "best_model, calibrator, threshold, SHAP explainer, metadata" },
  { label: "outputs/", value: "evaluation report, metrics JSON, figures, v1/v2 comparison, misses audit" },
  { label: "frontend/", value: "Next.js 14 observatory UI, 3D stage, Threat Console, Vercel config" },
  { label: "render.yaml", value: "Render web service blueprint for the FastAPI backend" },
];

const V1_VS_V2_ROWS = [
  { metric: "Recall (floor ≥ 0.98)", v1: "0.9867", v2: "0.9920", delta: "+0.0053" },
  { metric: "F2 score (β = 2)", v1: "0.7508", v2: "0.9746", delta: "+0.2238" },
  { metric: "PR-AUC", v1: "0.6407", v2: "0.9958", delta: "+0.3551" },
  { metric: "Precision", v1: "0.3838", v2: "0.9106", delta: "+0.5268" },
  { metric: "ROC-AUC", v1: "0.9696", v2: "0.9998", delta: "+0.0302" },
  { metric: "Missed PHAs (of 750)", v1: "10", v2: "6", delta: "−4" },
  { metric: "False positives (of 11,798)", v1: "1,188", v2: "73", delta: "−1,115" },
  { metric: "ECE (15 bins)", v1: "0.0043", v2: "0.0015", delta: "−0.0028" },
] as const;

export function InfoModal({ open, initialTab, metrics, onClose }: InfoModalProps) {
  const [tab, setTab] = useState<InfoTab>(initialTab);
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    setTab(initialTab);
    const previous = document.activeElement as HTMLElement | null;
    const timer = window.setTimeout(() => closeRef.current?.focus(), 40);

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("keydown", onKeyDown);
      previous?.focus?.();
    };
  }, [open, initialTab, onClose]);

  if (!open || typeof document === "undefined") return null;

  const test = metrics.test;
  const dataset = metrics.dataset;
  const rows = metrics.cv_summary ?? [];
  const calibration = metrics.calibration?.val;

  return createPortal(
    <div
      className="pointer-events-auto fixed inset-0 z-[80] flex items-center justify-center p-3 sm:p-6"
      data-lenis-prevent
    >
      <button
        type="button"
        aria-label="Close model card"
        tabIndex={-1}
        onClick={onClose}
        className="absolute inset-0 cursor-default bg-[#070a10]/75 backdrop-blur-sm"
      />

      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="model-card-title"
        className="glass-panel-strong relative flex max-h-[88vh] w-full max-w-3xl flex-col rounded-2xl"
      >
        <div className="flex items-start justify-between gap-4 border-b border-line px-5 py-4 sm:px-7">
          <div>
            <p className="eyebrow text-cyber">Model card · verified run</p>
            <h2
              id="model-card-title"
              className="mt-1.5 font-display text-[26px] font-medium leading-tight tracking-[-0.02em] text-ink sm:text-[28px]"
            >
              Methodology &amp; provenance
            </h2>
          </div>
          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            aria-label="Close model card"
            className="rounded-full border border-line bg-black/10 p-2 text-muted transition-colors hover:border-line-strong hover:text-ink"
          >
            <X size={16} />
          </button>
        </div>

        <div
          className="flex gap-1 border-b border-line px-5 pt-2 sm:px-7"
          role="tablist"
          aria-label="Model card sections"
        >
          <button
            type="button"
            role="tab"
            aria-selected={tab === "methodology"}
            onClick={() => setTab("methodology")}
            className={`flex items-center gap-1.5 border-b-2 px-3 py-2.5 text-[12px] font-medium transition-colors ${
              tab === "methodology"
                ? "border-cyber text-ink"
                : "border-transparent text-quiet hover:text-muted"
            }`}
          >
            <BookOpen size={13} /> Methodology
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "repository"}
            onClick={() => setTab("repository")}
            className={`flex items-center gap-1.5 border-b-2 px-3 py-2.5 text-[12px] font-medium transition-colors ${
              tab === "repository"
                ? "border-cyber text-ink"
                : "border-transparent text-quiet hover:text-muted"
            }`}
          >
            <GitBranch size={13} /> Repository
          </button>
        </div>

        <div className="hud-scroll flex-1 overflow-y-auto overscroll-contain px-5 py-5 sm:px-7 sm:py-6">
          {tab === "methodology" ? (
            <div className="space-y-6">
              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                {[
                  { label: "Training rows", value: formatCount(dataset.rows) },
                  { label: "Unique asteroids", value: formatCount(dataset.unique_asteroids) },
                  { label: "PHA rate", value: formatPercent(dataset.positive_rate_rows, 2) },
                  { label: "Hold-out rows", value: formatCount(test.support) },
                ].map((item) => (
                  <div key={item.label} className="rounded-xl border border-line bg-black/10 p-3">
                    <p className="text-[10px] font-medium uppercase tracking-[0.1em] text-quiet">{item.label}</p>
                    <p className="mt-1.5 font-mono text-[15px] font-medium text-ink tabular-nums">{item.value}</p>
                  </div>
                ))}
              </div>

              <ol className="space-y-4">
                {[
                  {
                    title: "Real NASA/JPL data",
                    body: (
                      <>
                        <span className="font-mono text-ink">{formatCount(dataset.rows)}</span> close-approach rows from{" "}
                        <span className="font-mono text-ink">{formatCount(dataset.unique_asteroids)}</span> asteroids (
                        {dataset.date_min ?? "2000-01-01"} to {dataset.date_max ?? "2026-12-30"}). Source: JPL CNEOS CAD
                        within 0.3 AU, joined with the JPL SBDB NEO table for the real PHA flag and orbital elements
                        (MOID, eccentricity, perihelion distance, inclination).{" "}
                        <span className="font-mono text-ink">{formatCount(dataset.pha_rows)}</span> PHA rows (
                        {formatPercent(dataset.positive_rate_rows, 2)}).
                      </>
                    ),
                  },
                  {
                    title: "Leak-free grouped splits",
                    body: (
                      <>
                        Every asteroid stays in one split, checked by SHA-256 digest with zero overlap. Train{" "}
                        <span className="font-mono text-ink">58,527</span> rows, validation{" "}
                        <span className="font-mono text-ink">12,545</span>, hold-out test{" "}
                        <span className="font-mono text-ink">12,548</span>. Scalers and imputers are fitted inside each
                        fold. No SMOTE.
                      </>
                    ),
                  },
                  {
                    title: "Train-only cross-validation and tuning",
                    body: (
                      <>
                        5-fold StratifiedGroupKFold on the train split only. Four candidates: logistic regression,
                        random forest, XGBoost and LightGBM. Optuna TPE (12 trials) tunes XGBoost and LightGBM.
                        Selection picks the highest validation PR-AUC among models that meet the recall floor, with F2
                        as the tie-break.
                      </>
                    ),
                  },
                  {
                    title: "Isotonic calibration",
                    body: (
                      <>
                        Fitted on out-of-fold validation predictions around the frozen model. Validation Brier{" "}
                        <span className="font-mono text-ink">{calibration?.raw_brier?.toFixed(6) ?? "—"}</span> →{" "}
                        <span className="font-mono text-ink">{calibration?.calibrated_oof_brier?.toFixed(6) ?? "—"}</span>
                        ; ECE <span className="font-mono text-ink">{calibration?.raw_ece?.toFixed(5) ?? "—"}</span> →{" "}
                        <span className="font-mono text-ink">{calibration?.calibrated_oof_ece?.toFixed(5) ?? "—"}</span>.{" "}
                        {metrics.calibration?.reason ??
                          (metrics.calibrated
                            ? "Calibration was applied."
                            : "Calibration was evaluated and not applied.")}{" "}
                        Hold-out ECE <span className="font-mono text-ink">{metrics.test_ece.toFixed(4)}</span>.
                      </>
                    ),
                  },
                  {
                    title: "Recall-first threshold",
                    body: (
                      <>
                        The threshold maximizes F2 (β = <span className="font-mono text-ink">{metrics.fbeta.toFixed(0)}</span>)
                        subject to validation recall ≥{" "}
                        <span className="font-mono text-ink">{formatPercent(metrics.recall_floor, 0)}</span>. Locked
                        decision threshold τ* ={" "}
                        <span className="font-mono text-ink">{formatPercent(metrics.threshold, 2)}</span>. Watchlist line
                        = 0.5 × τ* ={" "}
                        <span className="font-mono text-ink">{formatPercent(metrics.watchlist_threshold, 2)}</span>.
                        Training stops if validation recall falls below 95%.
                      </>
                    ),
                  },
                  {
                    title: "TreeSHAP explanations",
                    body: (
                      <>
                        TreeSHAP on the served XGBoost margin in{" "}
                        {metrics.shap.output_space.replace("_", " ")} space across{" "}
                        <span className="font-mono text-ink">{metrics.features.length}</span> features.{" "}
                        {metrics.calibrated
                          ? "The margin is then mapped to a probability by the validation isotonic calibrator."
                          : "The margin is mapped directly to a probability."}{" "}
                        Base value{" "}
                        <span className="font-mono text-ink">{metrics.shap.base_value.toFixed(4)}</span>; additivity
                        max error{" "}
                        <span className="font-mono text-ink">
                          {metrics.shap.additivity_max_abs_error?.toExponential(1) ?? "n/a"}
                        </span>
                        . The hold-out split was evaluated once, after model, calibrator and threshold were frozen.
                      </>
                    ),
                  },
                ].map((step, index) => (
                  <li key={step.title} className="flex gap-3.5">
                    <span className="mt-0.5 font-mono text-[11px] font-medium text-cyber">
                      {String(index + 1).padStart(2, "0")}
                    </span>
                    <div>
                      <p className="font-display text-[15px] font-medium tracking-[-0.01em] text-ink">{step.title}</p>
                      <p className="mt-1 max-w-[62ch] text-[12.5px] leading-[1.68] text-muted">{step.body}</p>
                    </div>
                  </li>
                ))}
              </ol>

              {rows.length > 0 && (
                <div>
                  <p className="mb-2 text-[11.5px] font-medium text-muted">Grouped cross-validation · out-of-fold metrics</p>
                  <div className="overflow-x-auto rounded-xl border border-line">
                    <table className="w-full min-w-[520px] border-collapse text-left">
                      <thead>
                        <tr className="border-b border-line bg-black/15 text-[10px] uppercase tracking-[0.08em] text-quiet">
                          <th className="px-3 py-2.5 font-medium">Model</th>
                          <th className="px-3 py-2.5 font-medium">PR-AUC</th>
                          <th className="px-3 py-2.5 font-medium">Recall</th>
                          <th className="px-3 py-2.5 font-medium">F2</th>
                          <th className="px-3 py-2.5 font-medium">Missed</th>
                        </tr>
                      </thead>
                      <tbody className="text-[11.5px]">
                        {rows.map((row) => {
                          const selected = row.model === metrics.model_name;
                          return (
                            <tr
                              key={row.model}
                              className={`border-b border-line last:border-0 ${
                                selected ? "bg-cyber/[0.06] text-ink" : "text-muted"
                              }`}
                            >
                              <td className="px-3 py-2.5">
                                {({ logistic_regression: "Logistic regression", random_forest: "Random forest", xgboost: "XGBoost", lightgbm: "LightGBM" } as Record<string, string>)[row.model] ?? row.model.replace(/_/g, " ")}
                                {selected && (
                                  <span className="ml-2 rounded-full border border-cyber/35 px-2 py-0.5 font-mono text-[9px] text-cyber">
                                    selected
                                  </span>
                                )}
                              </td>
                              <td className="px-3 py-2.5 font-mono tabular-nums">{row.oof_pr_auc.toFixed(4)}</td>
                              <td className="px-3 py-2.5 font-mono tabular-nums">{formatPercent(row.oof_recall, 2)}</td>
                              <td className="px-3 py-2.5 font-mono tabular-nums">{row.oof_fbeta.toFixed(4)}</td>
                              <td className="px-3 py-2.5 font-mono tabular-nums">{row.oof_false_negatives}</td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              <div>
                <p className="mb-2 text-[11.5px] font-medium text-muted">
                  Hold-out comparison · v1 telemetry (10 features) vs. v2 + JPL orbital elements (18 features)
                </p>
                <div className="overflow-x-auto rounded-xl border border-line">
                  <table className="w-full min-w-[520px] border-collapse text-left">
                    <thead>
                      <tr className="border-b border-line bg-black/15 text-[10px] uppercase tracking-[0.08em] text-quiet">
                        <th className="px-3 py-2.5 font-medium">Hold-out metric</th>
                        <th className="px-3 py-2.5 text-right font-medium">v1 baseline</th>
                        <th className="px-3 py-2.5 text-right font-medium text-cyber">v2 orbital</th>
                        <th className="px-3 py-2.5 text-right font-medium text-sage">Delta</th>
                      </tr>
                    </thead>
                    <tbody className="text-[11.5px]">
                      {V1_VS_V2_ROWS.map((row) => (
                        <tr key={row.metric} className="border-b border-line text-muted last:border-0">
                          <td className="px-3 py-2 text-ink">{row.metric}</td>
                          <td className="px-3 py-2 text-right font-mono tabular-nums">{row.v1}</td>
                          <td className="px-3 py-2 text-right font-mono font-medium text-ink tabular-nums">{row.v2}</td>
                          <td className="px-3 py-2 text-right font-mono text-sage tabular-nums">{row.delta}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="flex items-start gap-2.5 rounded-xl border border-gate/25 bg-gate/[0.05] p-3.5">
                <ShieldCheck size={16} className="mt-0.5 shrink-0 text-gate" />
                <p className="text-[11.5px] leading-[1.68] text-muted">
                  Locked hold-out · recall{" "}
                  <span className="font-mono text-ink">{formatPercent(test.recall, 2)}</span> (
                  <span className="font-mono text-ink">{test.true_positives}</span> TP /{" "}
                  <span className="font-mono text-ink">{test.false_negatives}</span> missed) · F2{" "}
                  <span className="font-mono text-ink">{test.f2.toFixed(4)}</span> · PR-AUC{" "}
                  <span className="font-mono text-ink">{test.pr_auc.toFixed(4)}</span> · precision{" "}
                  <span className="font-mono text-ink">{formatPercent(test.precision, 2)}</span> · ROC-AUC{" "}
                  <span className="font-mono text-ink">{test.roc_auc.toFixed(4)}</span> · ECE{" "}
                  <span className="font-mono text-ink">{metrics.test_ece.toFixed(4)}</span>
                </p>
              </div>
            </div>
          ) : (
            <div className="space-y-6">
              <div>
                <p className="mb-2 text-[11.5px] font-medium text-muted">Repository layout</p>
                <ul className="divide-y divide-line rounded-xl border border-line bg-black/10">
                  {PIPELINE_ROWS.map((row) => (
                    <li key={row.label} className="flex flex-col gap-0.5 px-3.5 py-2.5 sm:flex-row sm:gap-4">
                      <span className="w-48 shrink-0 font-mono text-[10.5px] text-cyber">{row.label}</span>
                      <span className="text-[12px] leading-relaxed text-muted">{row.value}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div>
                <p className="mb-2 text-[11.5px] font-medium text-muted">Run both services · PowerShell</p>
                <pre className="hud-scroll overflow-x-auto rounded-xl border border-line bg-[#090d15] p-4 font-mono text-[10.5px] leading-relaxed text-muted">
{`# Terminal 1 · FastAPI inference service (port 8000)
cd "C:\\Users\\Norris\\OneDrive\\Asteroid Threat Classifier"
.\\.venv\\Scripts\\Activate.ps1
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2 · Next.js observatory UI (port 3000)
cd "C:\\Users\\Norris\\OneDrive\\Asteroid Threat Classifier\\frontend"
npm run dev`}
                </pre>
              </div>

              <div className="rounded-xl border border-line bg-black/10 p-4">
                <p className="mb-1.5 text-[11.5px] font-medium text-muted">Data provenance</p>
                <p className="max-w-[64ch] text-[12px] leading-[1.68] text-muted">
                  The active training source is NASA/JPL CNEOS bulk data: CAD close approaches within 0.3 AU, joined
                  with JPL SBDB for the PHA label and orbital elements (no API key). NASA NeoWs ingestion is also
                  implemented. A full NeoWs-only pull needs a free registered NASA_API_KEY because DEMO_KEY is limited
                  to 10 NeoWs requests per hour.
                </p>
              </div>

              <div className="rounded-xl border border-line bg-black/10 p-4">
                <p className="mb-1.5 text-[11.5px] font-medium text-muted">Deployment</p>
                <p className="max-w-[64ch] text-[12px] leading-[1.68] text-muted">
                  The FastAPI service ships with <span className="font-mono text-[10.5px] text-cyber">render.yaml</span>{" "}
                  for Render. The Next.js UI ships with{" "}
                  <span className="font-mono text-[10.5px] text-cyber">frontend/vercel.json</span> for Vercel. Set{" "}
                  <span className="font-mono text-[10.5px] text-cyber">NEXT_PUBLIC_API_URL</span> to the Render URL and
                  add the Vercel URL to <span className="font-mono text-[10.5px] text-cyber">CORS_ORIGINS</span> on
                  Render. The root README has the complete checklist.
                </p>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-cyber/20 bg-cyber/[0.04] p-3.5">
                <p className="max-w-[46ch] text-[11.5px] leading-relaxed text-muted">
                  {REPO_URL
                    ? "Remote repository link configured via NEXT_PUBLIC_REPO_URL."
                    : "No remote repository URL is set. Add NEXT_PUBLIC_REPO_URL to frontend/.env.local to enable the link."}
                </p>
                {REPO_URL && (
                  <a
                    href={REPO_URL}
                    target="_blank"
                    rel="noreferrer noopener"
                    className="rounded-full border border-line-strong bg-black/15 px-4 py-2 text-[11.5px] font-medium text-ink transition-colors hover:border-cyber/40"
                  >
                    Open repository
                  </a>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>,
    document.body,
  );
}
