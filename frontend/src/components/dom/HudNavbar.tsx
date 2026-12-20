"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import { Radar, SlidersHorizontal, Volume2, VolumeX } from "lucide-react";
import { scrollToAct } from "@/components/dom/SmoothScroll";
import { disableSound, disposeSound, toggleSound } from "@/utils/soundEngine";
import { formatPercent } from "@/utils/math";

export type BackendStatus = "loading" | "live" | "offline";

interface HudNavbarProps {
  status: BackendStatus;
  threshold: number;
}

const NAV_ITEMS = [
  { act: 0, label: "Overview" },
  { act: 1, label: "Threshold" },
  { act: 2, label: "Explainability" },
] as const;

export function HudNavbar({ status, threshold }: HudNavbarProps) {
  const [soundOn, setSoundOn] = useState(false);

  useEffect(() => {
    return () => {
      disableSound();
      disposeSound();
    };
  }, []);

  const onToggleSound = useCallback(async () => {
    const next = await toggleSound();
    setSoundOn(next);
  }, []);

  const statusMeta =
    status === "live"
      ? { dot: "bg-gate", text: "text-sage", label: "Live model", title: "Connected to the inference service" }
      : status === "loading"
        ? { dot: "bg-watch", text: "text-watch", label: "Checking model", title: "Checking the inference service" }
        : { dot: "bg-cyber", text: "text-cyber", label: "Offline fallback", title: "API offline. Showing locked hold-out metrics and simulated inference." };

  return (
    <header className="pointer-events-none fixed inset-x-0 top-0 z-30 flex justify-center px-3 pt-4 sm:px-6 sm:pt-5">
      <nav
        aria-label="Primary"
        className="glass-panel pointer-events-auto flex w-full max-w-5xl items-center justify-between gap-3 rounded-full py-1.5 pl-3 pr-1.5 sm:pl-4 sm:pr-2"
      >
        <button
          type="button"
          onClick={() => scrollToAct(0)}
          className="group flex min-w-0 items-center gap-2.5 text-left"
          aria-label="CNEOS Planetary Defense Observatory, back to overview"
        >
          <span className="relative flex h-8 w-8 shrink-0 items-center justify-center rounded-full border border-line bg-white/[0.04] text-cyber">
            <Radar size={15} strokeWidth={1.6} />
            <span className="sonar-ping absolute inset-0 rounded-full border border-cyber/30" aria-hidden="true" />
          </span>
          <span className="min-w-0 leading-none">
            <span className="block truncate font-display text-[14px] font-semibold tracking-[-0.01em] text-ink sm:text-[15px]">
              CNEOS <span className="font-serif text-[17px] font-normal italic text-cyber">Observatory</span>
            </span>
            <span className="mt-1 hidden text-[10px] font-medium tracking-[0.02em] text-quiet sm:block">
              Asteroid Threat Classifier
            </span>
          </span>
        </button>

        <div className="hidden items-center gap-0.5 rounded-full border border-line bg-black/10 p-1 lg:flex">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.label}
              type="button"
              onClick={() => scrollToAct(item.act)}
              className="rounded-full px-3 py-1.5 text-[12px] font-medium text-muted transition-colors hover:bg-white/[0.06] hover:text-ink"
            >
              {item.label}
            </button>
          ))}
          <Link
            href="/console"
            className="rounded-full px-3 py-1.5 text-[12px] font-medium text-muted transition-colors hover:bg-white/[0.06] hover:text-ink"
          >
            Console
          </Link>
        </div>

        <div className="flex shrink-0 items-center gap-2">
          <span
            title={`${statusMeta.title} · decision threshold ${formatPercent(threshold, 2)}`}
            className="hidden items-center gap-2 rounded-full border border-line bg-black/10 px-2.5 py-1.5 text-[11px] font-medium xl:flex"
          >
            <span className={`h-1.5 w-1.5 rounded-full ${statusMeta.dot} ${status === "live" ? "pulse-dot" : ""}`} />
            <span className={statusMeta.text}>{statusMeta.label}</span>
          </span>

          <button
            type="button"
            onClick={onToggleSound}
            aria-pressed={soundOn}
            aria-label={soundOn ? "Mute ambient observatory sound" : "Enable ambient observatory sound"}
            title={soundOn ? "Mute ambient sound" : "Enable ambient sound"}
            className={`hidden h-8 w-8 items-center justify-center rounded-full border transition-colors sm:flex ${
              soundOn
                ? "border-cyber/40 bg-cyber/10 text-cyber"
                : "border-line bg-black/10 text-quiet hover:text-ink"
            }`}
          >
            {soundOn ? <Volume2 size={14} /> : <VolumeX size={14} />}
          </button>

          <Link
            href="/console"
            className="flex items-center gap-1.5 rounded-full bg-ink px-3.5 py-2 text-[12px] font-medium text-[#0b0f17] transition-colors hover:bg-white sm:px-4"
          >
            <SlidersHorizontal size={13} />
            <span className="hidden sm:inline">Open console</span>
            <span className="sm:hidden">Console</span>
          </Link>
        </div>
      </nav>
    </header>
  );
}
