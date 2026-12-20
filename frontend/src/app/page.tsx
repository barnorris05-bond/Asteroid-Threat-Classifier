"use client";

import dynamic from "next/dynamic";
import { useEffect, useState } from "react";
import { SmoothScroll } from "@/components/dom/SmoothScroll";
import { Preloader } from "@/components/dom/Preloader";
import { HudNavbar } from "@/components/dom/HudNavbar";
import { HudChrome } from "@/components/dom/HudChrome";
import { ScrollSections } from "@/components/dom/ScrollSections";
import { useBackend } from "@/hooks/useBackend";
import { sceneStore } from "@/state/sceneStore";

const SceneCanvas = dynamic(
  () => import("@/components/canvas/SceneCanvas").then((module) => module.SceneCanvas),
  { ssr: false, loading: () => null },
);

export default function Home() {
  const { metrics, status } = useBackend();
  const [lowPower, setLowPower] = useState(false);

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

  return (
    <>
      <SceneCanvas lowPower={lowPower} />

      <SmoothScroll />
      <Preloader featureCount={metrics.features.length} />

      <HudNavbar status={status} threshold={metrics.threshold} />
      <HudChrome threshold={metrics.threshold} watchlistThreshold={metrics.watchlist_threshold} />

      <ScrollSections metrics={metrics} backendStatus={status} />
    </>
  );
}
