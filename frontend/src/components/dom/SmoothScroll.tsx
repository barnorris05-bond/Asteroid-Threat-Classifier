"use client";

import { useEffect } from "react";
import Lenis from "lenis";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { actFromProgress, sceneStore } from "@/state/sceneStore";
import { clamp } from "@/utils/math";

gsap.registerPlugin(ScrollTrigger);

let lenisInstance: Lenis | null = null;

const ACT_TARGETS = [0, 0.3, 0.56, 0.86] as const;

function writeProgress(progress: number, velocity: number): void {
  const next = clamp(progress, 0, 1);
  sceneStore.scrollProgress = next;
  sceneStore.scrollVelocity = velocity;
  sceneStore.activeAct = actFromProgress(next);
}

/** Scroll to one of the four acts. Uses Lenis when active, native scroll otherwise. */
export function scrollToAct(index: number): void {
  const act = Math.max(0, Math.min(ACT_TARGETS.length - 1, Math.round(index)));
  const maxScroll = Math.max(0, document.documentElement.scrollHeight - window.innerHeight);
  const target = maxScroll * ACT_TARGETS[act];

  if (lenisInstance && !sceneStore.prefersReducedMotion) {
    lenisInstance.scrollTo(target, { duration: 1.35, lock: false });
    return;
  }
  window.scrollTo({ top: target, behavior: sceneStore.prefersReducedMotion ? "auto" : "smooth" });
}

/** Scroll to an element by id. Falls back to native scrolling. */
export function scrollToElement(id: string): void {
  const element = document.getElementById(id);
  if (!element) return;
  if (lenisInstance && !sceneStore.prefersReducedMotion) {
    lenisInstance.scrollTo(element, { offset: -72, duration: 1.25 });
    return;
  }
  element.scrollIntoView({ behavior: sceneStore.prefersReducedMotion ? "auto" : "smooth" });
}

/**
 * Lenis inertial scroll synced to the GSAP ticker and ScrollTrigger.
 * Writes raw scroll values into sceneStore. No React state is touched while scrolling.
 */
export function SmoothScroll() {
  useEffect(() => {
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    const reduced = media.matches;
    sceneStore.prefersReducedMotion = reduced;

    let rafId = 0;

    const handleNativeScroll = () => {
      const max = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      writeProgress(window.scrollY / max, 0);
    };

    if (reduced) {
      handleNativeScroll();
      window.addEventListener("scroll", handleNativeScroll, { passive: true });
      window.addEventListener("resize", handleNativeScroll);
      return () => {
        window.removeEventListener("scroll", handleNativeScroll);
        window.removeEventListener("resize", handleNativeScroll);
      };
    }

    const lenis = new Lenis({
      lerp: 0.085,
      wheelMultiplier: 1.0,
      touchMultiplier: 1.5,
      autoRaf: false,
      smoothWheel: true,
    });
    lenisInstance = lenis;

    const onLenisScroll = () => {
      const limit = lenis.limit > 0 ? lenis.limit : Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      writeProgress(lenis.scroll / limit, clamp(lenis.velocity / 55, -1.5, 1.5));
      ScrollTrigger.update();
    };

    lenis.on("scroll", onLenisScroll);

    const tick = (time: number) => {
      lenis.raf(time * 1000);
    };
    gsap.ticker.add(tick);
    gsap.ticker.lagSmoothing(0);
    onLenisScroll();

    return () => {
      cancelAnimationFrame(rafId);
      gsap.ticker.remove(tick);
      gsap.ticker.lagSmoothing(500, 33);
      lenis.off("scroll", onLenisScroll);
      lenis.destroy();
      lenisInstance = null;
    };
  }, []);

  return null;
}
