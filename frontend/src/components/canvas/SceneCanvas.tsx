"use client";

import React, { Component, useEffect, type ReactNode } from "react";
import * as THREE from "three";
import { Canvas, useThree } from "@react-three/fiber";
import { Stars } from "@react-three/drei";
import { sceneStore, updatePointerFromEvent } from "@/state/sceneStore";
import { SceneDirector } from "@/components/canvas/SceneDirector";
import { EarthOrbitalPerimeter } from "@/components/canvas/EarthOrbitalPerimeter";
import { NeoSwarm } from "@/components/canvas/NeoSwarm";
import { ParticleDissolveScanner } from "@/components/canvas/ParticleDissolveScanner";
import { PostEffects } from "@/components/canvas/PostEffects";

const VOID = new THREE.Color("#0b0f17");

/** Calls gl.compile once the scene graph is mounted, then marks the stage loaded. */
function SceneBoot() {
  const { gl, scene, camera } = useThree();

  useEffect(() => {
    let cancelled = false;
    let compileTimer = 0;
    let readyTimer = 0;

    // Timers, not rAF: boot must finish even when the tab is in the background.
    sceneStore.loadProgress = 45;
    compileTimer = window.setTimeout(() => {
      if (cancelled) return;
      try {
        gl.compile(scene, camera);
      } catch (error) {
        console.warn("[CNEOS] shader precompile skipped", error);
      }
      sceneStore.loadProgress = 80;
      readyTimer = window.setTimeout(() => {
        if (cancelled) return;
        sceneStore.loadProgress = 100;
        sceneStore.isLoaded = true;
      }, 140);
    }, 60);

    return () => {
      cancelled = true;
      window.clearTimeout(compileTimer);
      window.clearTimeout(readyTimer);
      // Re-arm boot state if this component remounts (StrictMode or route change).
      sceneStore.isLoaded = false;
      sceneStore.loadProgress = 0;
    };
  }, [gl, scene, camera]);

  return null;
}

class SceneErrorBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state: { failed: boolean } = { failed: false };

  static getDerivedStateFromError(): { failed: boolean } {
    return { failed: true };
  }

  componentDidCatch(error: Error): void {
    console.warn("[CNEOS] WebGL stage unavailable, using CSS fallback", error.message);
    sceneStore.loadProgress = 100;
    sceneStore.isLoaded = true;
  }

  render(): ReactNode {
    if (this.state.failed) {
      return (
        <div
          aria-hidden="true"
          className="absolute inset-0"
          style={{
            background:
              "radial-gradient(circle at 50% 46%, rgba(125,211,252,0.13), transparent 36%), radial-gradient(circle at 50% 48%, #162233 0%, #0e1622 40%, #0b0f17 72%)",
          }}
        />
      );
    }
    return this.props.children;
  }
}

interface SceneCanvasProps {
  lowPower: boolean;
}

/**
 * Fixed procedural WebGL stage. It never re-renders on scroll or pointer move.
 * Only navigation, the console drawer and the HUD sit above it.
 */
export function SceneCanvas({ lowPower }: SceneCanvasProps) {
  useEffect(() => {
    const onPointerMove = (event: PointerEvent) => {
      updatePointerFromEvent(event.clientX, event.clientY);
    };
    window.addEventListener("pointermove", onPointerMove, { passive: true });
    return () => window.removeEventListener("pointermove", onPointerMove);
  }, []);

  return (
    <div
      className="pointer-events-none fixed inset-0 z-0"
      aria-hidden="true"
      style={{
        background:
          "radial-gradient(ellipse 62% 56% at 52% 46%, rgba(42, 72, 104, 0.34), transparent 70%), #0b0f17",
      }}
    >
      <SceneErrorBoundary>
        <Canvas
          flat
          dpr={lowPower ? [1, 1.5] : [1, 2]}
          gl={{
            antialias: true,
            alpha: false,
            stencil: false,
            powerPreference: "high-performance",
          }}
          camera={{ fov: 46, near: 0.1, far: 220, position: [0, 3.2, 16] }}
          onCreated={({ gl }) => {
            gl.setClearColor(VOID, 1);
          }}
        >
          <color attach="background" args={["#0b0f17"]} />
          <fog attach="fog" args={["#0b0f17", 22, 50]} />

          <ambientLight intensity={0.48} color="#b8c7dc" />
          <hemisphereLight args={["#8fb6d9", "#0b0f17", 0.5]} />
          <directionalLight position={[7, 8, 11]} intensity={1.9} color="#edf0f5" />
          <directionalLight position={[-9, -4, -6]} intensity={0.42} color="#7dd3fc" />

          <Stars
            radius={95}
            depth={55}
            count={lowPower ? 1300 : 3000}
            factor={2.8}
            saturation={0}
            fade
            speed={sceneStore.prefersReducedMotion ? 0 : 0.28}
          />

          <SceneDirector />
          <EarthOrbitalPerimeter />
          <NeoSwarm lowPower={lowPower} />
          <ParticleDissolveScanner lowPower={lowPower} />
          <PostEffects lowPower={lowPower} />
          <SceneBoot />
        </Canvas>
      </SceneErrorBoundary>
    </div>
  );
}
