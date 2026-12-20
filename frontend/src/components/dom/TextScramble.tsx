"use client";

import { useEffect, useRef, useState } from "react";

interface TextScrambleProps {
  text: string;
  active: boolean;
  className?: string;
  /** Kept for API compatibility; uses a restrained institutional reveal. */
  speed?: number;
}

/**
 * Restrained editorial headline reveal (no noisy random-glyph scramble).
 * Immediately displays final text for reduced motion or background tabs.
 */
export function TextScramble({ text, active, className }: TextScrambleProps) {
  const [settled, setSettled] = useState(false);
  const hasRun = useRef(false);

  useEffect(() => {
    if (!active || hasRun.current) return;
    hasRun.current = true;
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches || document.hidden) {
      setSettled(true);
      return;
    }
    const timer = window.setTimeout(() => setSettled(true), 40);
    return () => window.clearTimeout(timer);
  }, [active]);

  useEffect(() => {
    setSettled(true);
  }, [text]);

  return (
    <span
      className={`${className ?? ""} transition-opacity duration-500 ease-out ${
        settled || !active ? "opacity-100" : "opacity-85"
      }`.trim()}
      aria-label={text}
    >
      {text}
    </span>
  );
}
