"use client";

import { useEffect, useRef, useState } from "react";

const GLYPHS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

interface TextScrambleProps {
  text: string;
  active: boolean;
  className?: string;
  /** Frames for the decode. Lower is faster. */
  speed?: number;
}

/**
 * Gentle letter-settle reveal, driven by a timer so it also settles in
 * background tabs. It jumps straight to the text for reduced motion.
 */
export function TextScramble({ text, active, className, speed = 30 }: TextScrambleProps) {
  const [display, setDisplay] = useState(text);
  const hasRun = useRef(false);

  useEffect(() => {
    if (!active || hasRun.current) return;
    hasRun.current = true;

    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setDisplay(text);
      return;
    }

    let frame = 0;
    let timer = 0;

    const settle = () => {
      window.clearInterval(timer);
      setDisplay(text);
    };

    const onVisibility = () => {
      if (document.hidden) settle();
    };

    const update = () => {
      frame += 1;
      if (document.hidden) {
        settle();
        return;
      }
      const revealed = Math.floor((frame / speed) * text.length);
      let out = "";
      for (let i = 0; i < text.length; i += 1) {
        const char = text[i];
        if (char === " ") out += " ";
        else if (i < revealed) out += char;
        else out += GLYPHS[Math.floor(Math.random() * GLYPHS.length)];
      }
      setDisplay(out);
      if (frame >= speed) settle();
    };

    if (document.hidden) {
      settle();
      return;
    }

    timer = window.setInterval(update, 18);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [text, active, speed]);

  // Reset when the incoming text changes (for example, live metrics arriving).
  useEffect(() => {
    hasRun.current = false;
    setDisplay(text);
  }, [text]);

  return (
    <span className={className} aria-label={text}>
      {display}
    </span>
  );
}
