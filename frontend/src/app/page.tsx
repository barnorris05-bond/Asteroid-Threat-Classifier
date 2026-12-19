"use client";

import dynamic from "next/dynamic";
import { useCallback, useEffect, useState } from "react";
import { SmoothScroll } from "@/components/dom/SmoothScroll";
import { Preloader } from "@/components/dom/Preloader";
import { HudNavbar, type BackendStatus } from "@/components/dom/HudNavbar";
import { HudChrome } from "@/components/dom/HudChrome";
import { ScrollSections } from "@/components/dom/ScrollSections";
import { ThreatConsole, type PresetRequest } from "@/components/dom/ThreatConsole";
import { getHealth, getMetrics, type ModelMetrics } from "@/utils/api";
import { FALLBACK_METRICS } from "@/utils/fallbackMetrics";
import { sceneStore } from "@/state/sceneStore";
import type { PresetKey } from "@/utils/presets";

const SceneCanvas = dynamic(
  () => import("@/components/canvas/SceneCanvas").then((module) => module.SceneCanvas),
  { ssr: false, loading: () => null },
);

interface BackendState {
  metrics: ModelMetrics;
  status: BackendStatus;
  error: string | null;
  refresh: () => Promise<void>;
}

/** Fetch verified metrics from FastAPI on mount. Falls back to the locked hold-out results. */
function useBackend(): BackendState {
  const [metrics, setMetrics] = useState<ModelMetrics>(FALLBACK_METRICS);
  const [status, setStatus] = useState<BackendStatus>("loading");
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setStatus("loading");
    setError(null);
    try {
      // Remote Render services sleep. Both probes get 60s; localhost stays fast.
      const [health, liveMetrics] = await Promise.all([getHealth(), getMetrics()]);
      if (health.status === "ok" && health.model_loaded) {
        setMetrics(liveMetrics);
        setStatus("live");
        return;
      }
      const message = "API is reachable but the model is not loaded.";
      console.warn("[API] Backend probe failed:", message);
      setError(message);
      setMetrics(FALLBACK_METRICS);
      setStatus("offline");
    } catch (caught) {
      const message = caught instanceof Error ? caught.message : "Network error";
      console.warn("[API] Backend probe failed:", message);
      setError(message);
      setMetrics(FALLBACK_METRICS);
      setStatus("offline");
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  return { metrics, status, error, refresh };
}

export default function Home() {
  const { metrics, status, error, refresh } = useBackend();
  const [lowPower, setLowPower] = useState(false);
  const [consoleOpen, setConsoleOpen] = useState(false);
  const [presetRequest, setPresetRequest] = useState<PresetRequest>({ key: "hazardous", nonce: 0 });

  // One-time device tiering: mobile (<768px) or <= 4 logical cores -> low-power GPU tier.
  useEffect(() => {
    const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    sceneStore.prefersReducedMotion = motionQuery.matches;

    const applyTier = () => {
      const mobile = window.innerWidth < 768;
      const cores = navigator.hardwareConcurrency ?? 8;
      const low = mobile || cores <= 4;
      sceneStore.isMobile = mobile;
      sceneStore.lowPower = low;
      setLowPower((previous) => (previous === low ? previous : low));
    };

    applyTier();
    window.addEventListener("resize", applyTier);

    const onMotionChange = (event: MediaQueryListEvent) => {
      sceneStore.prefersReducedMotion = event.matches;
    };
    motionQuery.addEventListener("change", onMotionChange);

    return () => {
      window.removeEventListener("resize", applyTier);
      motionQuery.removeEventListener("change", onMotionChange);
    };
  }, []);

  const openConsole = useCallback((preset: PresetKey = "hazardous") => {
    setPresetRequest((previous) => ({ key: preset, nonce: previous.nonce + 1 }));
    setConsoleOpen(true);
  }, []);

  const closeConsole = useCallback(() => setConsoleOpen(false), []);
  const openDefaultConsole = useCallback(() => openConsole("hazardous"), [openConsole]);

  return (
    <>
      <SceneCanvas lowPower={lowPower} />

      <SmoothScroll />
      <Preloader featureCount={metrics.features.length} />

      <HudNavbar status={status} threshold={metrics.threshold} onOpenConsole={openDefaultConsole} />
      <HudChrome threshold={metrics.threshold} watchlistThreshold={metrics.watchlist_threshold} />

      <ScrollSections metrics={metrics} backendStatus={status} onOpenConsole={openConsole} />

      <ThreatConsole
        open={consoleOpen}
        onClose={closeConsole}
        presetRequest={presetRequest}
        metrics={metrics}
        backendStatus={status}
        backendError={error}
        onRetryBackend={refresh}
      />
    </>
  );
}
