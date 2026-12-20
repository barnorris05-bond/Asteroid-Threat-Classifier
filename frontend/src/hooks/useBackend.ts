"use client";

import { useCallback, useEffect, useState } from "react";
import type { BackendStatus } from "@/components/dom/HudNavbar";
import { getHealth, getMetrics, type ModelMetrics } from "@/utils/api";
import { FALLBACK_METRICS } from "@/utils/fallbackMetrics";

export interface BackendState {
  metrics: ModelMetrics;
  status: BackendStatus;
  error: string | null;
  refresh: () => Promise<void>;
}

/**
 * Wake FastAPI via /health before fetching /model/metrics so a cold-starting
 * Render service handles one wake request instead of concurrent probes.
 * Falls back transparently to the locked hold-out results when offline.
 */
export function useBackend(): BackendState {
  const [metrics, setMetrics] = useState<ModelMetrics>(FALLBACK_METRICS);
  const [status, setStatus] = useState<BackendStatus>("loading");
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setStatus("loading");
    setError(null);
    try {
      const health = await getHealth();
      if (health.status !== "ok" || !health.model_loaded) {
        const message = "API is reachable but the model is not loaded.";
        console.warn("[API] Backend probe failed:", message);
        setError(message);
        setMetrics(FALLBACK_METRICS);
        setStatus("offline");
        return;
      }
      const liveMetrics = await getMetrics();
      setMetrics(liveMetrics);
      setStatus("live");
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
