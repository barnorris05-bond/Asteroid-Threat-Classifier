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
  refresh: () => Promise<void>;
}

/** Fetch verified metrics from FastAPI on mount. Falls back to the locked hold-out results. */
function useBackend(): BackendState {
  const [metrics, setMetrics] = useState<ModelMetrics>(FALLBACK_METRICS);
  const [status, setStatus] = useState<BackendStatus>("loading");

  const refresh = useCallback(async () => {
    setStatus("loading");
    try {
      const [health, liveMetrics] = await Promise.all([getHealth(3000), getMetrics(5000)]);
      if (health.status === "ok" && health.model_loaded) {
        setMetrics(liveMetrics);
        setStatus("live");
        return;
      }
      setMetrics(FALLBACK_METRICS);
      setStatus("offline");
    } catch {
      setMetrics(FALLBACK_METRICS);
      setStatus("offline");
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  return { metrics, status, refresh };
}

export default function Home() {
  const { metrics, status, refresh } = useBackend();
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
        onRetryBackend={refresh}
      />
    </>
  );
}
