"use client";

import { Suspense } from "react";
import { useSearchParams } from "next/navigation";
import { ThreatConsole } from "@/components/dom/ThreatConsole";
import { useBackend } from "@/hooks/useBackend";
import { PRESETS, type PresetKey } from "@/utils/presets";

function ConsoleRouteContent() {
  const { metrics, status, error, refresh } = useBackend();
  const searchParams = useSearchParams();
  const rawPreset = searchParams.get("preset") ?? "hazardous";
  const initialPreset: PresetKey = rawPreset in PRESETS ? (rawPreset as PresetKey) : "hazardous";

  return (
    <ThreatConsole
      initialPreset={initialPreset}
      metrics={metrics}
      backendStatus={status}
      backendError={error}
      onRetryBackend={refresh}
    />
  );
}

export default function ConsolePage() {
  return (
    <Suspense
      fallback={
        <div className="flex min-h-screen items-center justify-center bg-void text-sm text-muted">
          Initializing CNEOS Threat Console…
        </div>
      }
    >
      <ConsoleRouteContent />
    </Suspense>
  );
}
