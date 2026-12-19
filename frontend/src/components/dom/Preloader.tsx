"use client";

import { useEffect, useRef, useState } from "react";
import { sceneStore } from "@/state/sceneStore";

const BOOT_LINES = [
  { at: 0, label: "Linking NASA/JPL close-approach telemetry" },
  { at: 24, label: "Loading the calibrated classifier" },
  { at: 48, label: "Checking probability calibration" },
  { at: 70, label: "Preparing TreeSHAP feature explanations" },
  { at: 88, label: "Compiling the orbital stage" },
];

type Phase = "loading" | "fading" | "gone";

interface PreloaderProps {
  featureCount: number;
}

/** Calm observatory boot loader. Waits for SceneCanvas to call gl.compile and reports 00% -> 100%. */
export function Preloader({ featureCount }: PreloaderProps) {
  const [phase, setPhase] = useState<Phase>("loading");
  const percentRef = useRef<HTMLSpanElement>(null);
  const barRef = useRef<HTMLDivElement>(null);
  const lineRefs = useRef<Array<HTMLParagraphElement | null>>([]);

  useEffect(() => {
    const started = performance.now();
    const minimumMs = 1500;
    const failsafeMs = 5200;
    let intervalId = 0;
    let fadeTimer = 0;
    let goneTimer = 0;
    let displayed = 0;

    const finish = () => {
      setPhase("fading");
      fadeTimer = window.setTimeout(() => setPhase("gone"), 650);
    };

    const tick = () => {
      const elapsed = performance.now() - started;
      const sceneReady = sceneStore.isLoaded || sceneStore.loadProgress >= 100;
      const timeCreep = Math.min(90, (elapsed / minimumMs) * 70);

      if (elapsed > failsafeMs && !sceneReady) {
        sceneStore.loadProgress = 100;
        sceneStore.isLoaded = true;
      }

      const target = sceneReady ? 100 : Math.max(timeCreep, Math.min(sceneStore.loadProgress, 92));
      displayed += (target - displayed) * (sceneReady ? 0.32 : 0.14);
      if (target >= 100 && displayed > 99.2) displayed = 100;

      const rounded = Math.min(100, Math.round(displayed));
      if (percentRef.current) percentRef.current.textContent = String(rounded).padStart(2, "0");
      if (barRef.current) barRef.current.style.transform = `scaleX(${(displayed / 100).toFixed(4)})`;

      lineRefs.current.forEach((line, index) => {
        if (!line) return;
        const threshold = BOOT_LINES[index]?.at ?? 0;
        const reached = rounded >= threshold;
        line.style.opacity = reached ? "1" : "0.32";
        line.style.color = reached ? "rgba(237, 240, 245, 0.92)" : "rgba(110, 123, 145, 0.85)";
      });

      if (sceneReady && elapsed >= minimumMs && displayed >= 100) {
        window.clearInterval(intervalId);
        finish();
      }
    };

    // Timer-driven so the loader still completes in a background tab (rAF pauses there).
    tick();
    intervalId = window.setInterval(tick, 16);
    return () => {
      window.clearInterval(intervalId);
      window.clearTimeout(fadeTimer);
      window.clearTimeout(goneTimer);
    };
  }, []);

  if (phase === "gone") return null;

  return (
    <div
      role="status"
      aria-live="polite"
      aria-label="Loading orbital stage"
      className={`fixed inset-0 z-[100] flex flex-col items-center justify-center bg-[#0b0f17] px-6 transition-opacity duration-[600ms] ease-out ${
        phase === "fading" ? "pointer-events-none opacity-0" : "opacity-100"
      }`}
    >
      <div className="film-grain pointer-events-none absolute inset-0" />
      <div
        className="pointer-events-none absolute inset-0"
        style={{
          background:
            "radial-gradient(ellipse 62% 55% at 50% 44%, rgba(125,211,252,0.08), transparent 70%), radial-gradient(ellipse 38% 30% at 50% 82%, rgba(224,82,82,0.05), transparent 70%)",
        }}
      />

      <div className="relative w-full max-w-xl">
        <div className="mb-8 flex items-end justify-between gap-6">
          <div>
            <p className="eyebrow text-cyber">CNEOS · Planetary Defense Observatory</p>
            <h1 className="mt-2 font-display text-3xl font-medium leading-tight tracking-[-0.02em] text-ink sm:text-4xl">
              Planetary Defense <span className="font-serif text-[1.15em] font-normal italic text-cyber">Observatory</span>
            </h1>
          </div>
          <div className="text-right">
            <span ref={percentRef} className="font-mono text-5xl font-medium leading-none text-ink tabular-nums sm:text-6xl">
              00
            </span>
            <span className="ml-1 font-mono text-lg text-cyber">%</span>
          </div>
        </div>

        <div className="relative h-px w-full overflow-hidden bg-white/10">
          <div
            ref={barRef}
            className="h-full w-full origin-left bg-gradient-to-r from-cyber via-gate to-coral"
            style={{ transform: "scaleX(0)" }}
          />
        </div>

        <div className="mt-7 space-y-2">
          {BOOT_LINES.map((line, index) => (
            <p
              key={line.label}
              ref={(node) => {
                lineRefs.current[index] = node;
              }}
              className="text-[13px] transition-colors duration-300"
              style={{ opacity: 0.32 }}
            >
              {line.label}
            </p>
          ))}
        </div>

        <div className="mt-10 flex items-center justify-between text-[11px] text-quiet">
          <span>{featureCount} features · XGBoost classifier</span>
          <span className="flex items-center gap-2">
            <span className="blink inline-block h-1.5 w-1.5 rounded-full bg-gate" />
            Link stable
          </span>
        </div>
      </div>
    </div>
  );
}
