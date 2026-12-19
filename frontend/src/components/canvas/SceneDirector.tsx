"use client";

import { useEffect, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { sceneStore } from "@/state/sceneStore";
import { damp } from "@/utils/math";

gsap.registerPlugin(ScrollTrigger);

/** Pre-allocated look-at target. Never allocate in useFrame. */
const _lookTarget = new THREE.Vector3();

interface CameraRig {
  px: number;
  py: number;
  pz: number;
  lx: number;
  ly: number;
  lz: number;
}

const ACT_ONE: CameraRig = { px: 2.8, py: 0.8, pz: 9.2, lx: 0.2, ly: 0, lz: 0 };
const ACT_TWO: CameraRig = { px: -3.2, py: -1.2, pz: 6.4, lx: 0, ly: 0, lz: -1.0 };
const ACT_THREE: CameraRig = { px: 0, py: 6.5, pz: 11.5, lx: 0, ly: -0.5, lz: 0 };
const ACT_THREE_DRIFT: CameraRig = { px: 0.7, py: 6.1, pz: 10.8, lx: 0, ly: -0.45, lz: 0 };

/**
 * GSAP ScrollTrigger camera spline. Lenis drives the scroll position; ScrollTrigger
 * scrubs the rig, then useFrame damps the camera toward the rig with pointer parallax.
 */
export function SceneDirector() {
  const rigRef = useRef<CameraRig>({
    px: 0,
    py: 3.2,
    pz: 16.0,
    lx: 0,
    ly: 0,
    lz: 0,
  });
  const parallaxRef = useRef({ x: 0, y: 0 });

  useEffect(() => {
    const ctx = gsap.context(() => {
      const rig = rigRef.current;
      const timeline = gsap.timeline({
        defaults: { ease: "power2.inOut" },
        scrollTrigger: {
          trigger: "#scroll-container",
          start: "top top",
          end: "bottom bottom",
          scrub: 1.05,
          invalidateOnRefresh: true,
        },
      });

      // Timeline spans 0..1 of the scroll track: 4 acts with short holds.
      timeline
        .to(rig, { px: 0.35, py: 2.9, pz: 14.8, lx: 0, ly: 0, lz: 0, duration: 0.04 }, 0)
        .to(rig, { ...ACT_ONE, duration: 0.22 }, 0.02)
        .to(rig, { ...ACT_ONE, duration: 0.03 }, 0.24)
        .to(rig, { ...ACT_TWO, duration: 0.24 }, 0.26)
        .to(rig, { ...ACT_TWO, duration: 0.02 }, 0.5)
        .to(rig, { ...ACT_THREE, duration: 0.26 }, 0.52)
        .to(rig, { ...ACT_THREE_DRIFT, duration: 0.24 }, 0.78);
    });

    return () => ctx.revert();
  }, []);

  useFrame((state, delta) => {
    const dt = Math.min(delta, 0.1);
    const rig = rigRef.current;
    const parallax = parallaxRef.current;

    sceneStore.smoothProgress = damp(
      sceneStore.smoothProgress,
      sceneStore.scrollProgress,
      sceneStore.prefersReducedMotion ? 22 : 7.5,
      dt,
    );

    const targetX = sceneStore.prefersReducedMotion || sceneStore.isMobile ? 0 : sceneStore.pointer.x * 0.55;
    const targetY = sceneStore.prefersReducedMotion || sceneStore.isMobile ? 0 : sceneStore.pointer.y * 0.35;
    parallax.x = damp(parallax.x, targetX, 3.2, dt);
    parallax.y = damp(parallax.y, targetY, 3.2, dt);

    const camera = state.camera;
    camera.position.set(rig.px + parallax.x, rig.py + parallax.y, rig.pz);
    _lookTarget.set(rig.lx + parallax.x * 0.16, rig.ly + parallax.y * 0.12, rig.lz);
    camera.lookAt(_lookTarget);
  });

  return null;
}
