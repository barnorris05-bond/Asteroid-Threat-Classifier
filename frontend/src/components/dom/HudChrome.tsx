"use client";

import { useEffect, useRef } from "react";
import { ACT_COUNT, ACT_LABELS, sceneStore } from "@/state/sceneStore";
import { scrollToAct } from "@/components/dom/SmoothScroll";
import { formatPercent } from "@/utils/math";

interface HudChromeProps {
  threshold: number;
  watchlistThreshold: number;
}

const RAIL_LABELS = ["Orbit", "Threshold", "Attribution", "Console"];

/**
 * Fixed HUD chrome: top progress line, right-edge 4-stop route rail and bottom
 * telemetry bar. Reads sceneStore inside requestAnimationFrame and mutates the
 * DOM directly, so scrolling causes zero React re-renders.
 */
export function HudChrome({ threshold, watchlistThreshold }: HudChromeProps) {
  const progressRef = useRef<HTMLDivElement>(null);
  const actIndexRef = useRef<HTMLSpanElement>(null);
  const actNameRef = useRef<HTMLSpanElement>(null);
  const readoutRef = useRef<HTMLSpanElement>(null);
  const railRefs = useRef<Array<HTMLButtonElement | null>>([]);

  useEffect(() => {
    let rafId = 0;
    let lastAct = -1;
    let lastPercent = -1;

    const tick = () => {
      const progress = sceneStore.scrollProgress;
      if (progressRef.current) {
        progressRef.current.style.transform = `scaleX(${progress.toFixed(4)})`;
      }

      const percent = Math.round(progress * 100);
      if (percent !== lastPercent && actIndexRef.current) {
        actIndexRef.current.dataset.progress = String(percent);
        lastPercent = percent;
      }

      const act = sceneStore.activeAct;
      if (act !== lastAct) {
        lastAct = act;
        const meta = ACT_LABELS[act] ?? ACT_LABELS[0];
        if (actIndexRef.current) actIndexRef.current.textContent = meta.index;
        if (actNameRef.current) actNameRef.current.textContent = meta.name;
        if (readoutRef.current) readoutRef.current.textContent = meta.readout;
        railRefs.current.forEach((button, index) => {
          if (!button) return;
          button.classList.toggle("rail-active", index === act);
          button.setAttribute("aria-current", index === act ? "step" : "false");
        });
      }
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, []);

  return (
    <>
      {/* Top progress line */}
      <div className="pointer-events-none fixed inset-x-0 top-0 z-40 h-[2px] bg-white/[0.06]" aria-hidden="true">
        <div
          ref={progressRef}
          className="h-full w-full origin-left"
          style={{
            transform: "scaleX(0)",
            background: "linear-gradient(90deg, #7dd3fc 0%, #34d399 44%, #fbbf24 74%, #e05252 100%)",
          }}
        />
      </div>

      {/* Right-edge 4-stop route rail */}
      <nav
        aria-label="Section navigation"
        className="pointer-events-auto fixed right-2.5 top-1/2 z-30 hidden -translate-y-1/2 sm:block md:right-5"
      >
        <div className="flex flex-col items-end gap-5">
          {RAIL_LABELS.map((label, index) => (
            <button
              key={label}
              ref={(node) => {
                railRefs.current[index] = node;
              }}
              type="button"
              onClick={() => scrollToAct(index)}
              aria-label={`Go to section ${index + 1}: ${label}`}
              aria-current={index === 0 ? "step" : "false"}
              className={`rail-stop group flex items-center gap-2.5 ${index === 0 ? "rail-active" : ""}`}
            >
              <span className="pointer-events-none hidden rounded-full border border-line bg-[#0d1421]/90 px-2.5 py-1 text-[10px] font-medium text-muted opacity-0 shadow-soft backdrop-blur transition-all duration-200 group-hover:opacity-100 md:block">
                {label}
              </span>
              <span className="rail-label hidden font-mono text-[9px] tracking-[0.1em] text-quiet transition-colors group-hover:text-ink lg:block">
                {String(index + 1).padStart(2, "0")}
              </span>
              <span className="rail-dot relative flex h-3.5 w-3.5 items-center justify-center rounded-full border border-line-strong bg-[#0d1421] transition-all duration-300">
                <span className="rail-core block h-1 w-1 rounded-full bg-quiet transition-all duration-300" />
              </span>
            </button>
          ))}
        </div>
      </nav>

      {/* Bottom telemetry bar */}
      <footer className="pointer-events-none fixed inset-x-0 bottom-0 z-20">
        <div className="mx-auto flex max-w-[1600px] items-end justify-between gap-4 px-4 pb-4 sm:px-7 sm:pb-5">
          <div className="glass-panel flex items-center gap-3 rounded-full px-3.5 py-2">
            <span className="font-mono text-[11px] font-medium tracking-[0.04em] text-ink tabular-nums">
              <span ref={actIndexRef}>01</span>
              <span className="text-quiet"> / {String(ACT_COUNT).padStart(2, "0")}</span>
            </span>
            <span className="h-3 w-px bg-line" aria-hidden="true" />
            <span ref={actNameRef} className="text-[11.5px] font-medium text-muted">
              Orbital neighborhood
            </span>
          </div>

          <div className="glass-panel hidden items-center gap-2.5 rounded-full px-3.5 py-2 md:flex">
            <span className="h-1.5 w-1.5 rounded-full bg-cyber" aria-hidden="true" />
            <span ref={readoutRef} className="text-[11px] font-medium text-muted">
              36,996 near-Earth objects tracked
            </span>
          </div>

          <div className="flex flex-col items-end gap-1.5">
            <div className="glass-panel hidden items-center gap-3 rounded-full px-3.5 py-2 lg:flex">
              <span className="text-[11px] font-medium text-muted">
                Threshold <span className="font-mono text-[11px] text-ink tabular-nums">{formatPercent(threshold, 2)}</span>
              </span>
              <span className="h-3 w-px bg-line" aria-hidden="true" />
              <span className="text-[11px] font-medium text-muted">
                Watchlist <span className="font-mono text-[11px] text-watch tabular-nums">{formatPercent(watchlistThreshold, 2)}</span>
              </span>
            </div>
            <span className="flex items-center gap-2 text-[10px] font-medium text-quiet">
              <span className="hidden sm:inline">Scroll to explore</span>
              <span className="inline-block h-3 w-px bg-line" aria-hidden="true" />
              <span className="blink text-cyber">↓</span>
            </span>
          </div>
        </div>
      </footer>
    </>
  );
}
