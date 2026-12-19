# Exhaustive Master Frontend & 3D Scrollytelling Blueprint: Asteroid Threat Classifier (Planetary Defense Command UI)

> **Compatibility:** Drop-in `AGENTS.md` / `.cursorrules` / `.agent/rules/frontend.md` master specification for **Google Antigravity**, **Claude Code**, **DeepSeek (V3/R1)**, **GLM (4/5.x)**, **OpenAI Codex**, and **Cursor**.\
> **Project Pairing:** Built directly on top of **`asteroid_threat_classifier_master_methodology.md`** (NASA NeoWs API + StratifiedGroupKFold LightGBM/XGBoost + Recall $\ge 0.98$ circuit breaker + TreeSHAP explanations + FastAPI `/predict` backend).\
> **Selected Archetype:** **Mode 7 (Hybrid Scrollytelling Landing + Role/Inference Portal)** combining **Mode 4 (Orbital Horizon & Exclusion Zone Descent)** with **Mode 1 (Instanced HDR Keplerian Swarm)** and **Mode 5 (Laser Telemetry Scanline)**.

---

## Table of Contents

1. [Phase 0: Autonomous Architecture Classification & Mode Routing](#1-phase-0-autonomous-architecture-classification--mode-routing)
2. [Planetary Defense Visual Identity, Color Tokens & Typography](#2-planetary-defense-visual-identity-color-tokens--typography)
3. [Strict Engineering Guardrails (10 Zero-Stutter Laws)](#3-strict-engineering-guardrails-10-zero-stutter-laws)
4. [Locked Tech Stack & Complete Directory Architecture](#4-locked-tech-stack--complete-directory-architecture)
5. [The 4-Act Scrollytelling Narrative & Camera Flight Choreography](#5-the-4-act-scrollytelling-narrative--camera-flight-choreography)
6. [Core Engine & 3D Orbital Implementations (Production Reference Code)](#6-core-engine--3d-orbital-implementations)
   * [6.1 Mutable Zero-Re-Render Scene Store (`sceneStore.ts`)](#61-mutable-zero-re-render-scene-store)
   * [6.2 Frame-Rate Independent Damping & Orbital Math (`math.ts`)](#62-frame-rate-independent-damping--orbital-math)
   * [6.3 Procedural GLSL Earth & 0.05 AU MOID Shell (`EarthMoidShell.tsx`)](#63-procedural-glsl-earth--005-au-moid-shell)
   * [6.4 Instanced Keplerian NEO & PHA Swarm (`OrbitalField.tsx`)](#64-instanced-keplerian-neo--pha-swarm)
   * [6.5 GSAP ScrollTrigger Camera Spline (`SceneDirector.tsx`)](#65-gsap-scrolltrigger-camera-spline)
   * [6.6 Interactive Threat Simulator & SHAP Attribution Drawer (`ThreatConsole.tsx`)](#66-interactive-threat-simulator--shap-attribution-drawer)
   * [6.7 Cybernetic Glyph Scramble (`TextScramble.tsx`)](#67-cybernetic-glyph-scramble)
7. [Autonomous Execution Workflow (Phase 0 Recon → Phases 1–6 Build)](#7-autonomous-execution-workflow)
8. [Mobile Hardening, Low-Power GPU Tiering & Accessibility](#8-mobile-hardening-low-power-gpu-tiering--accessibility)
9. [Pre-Ship QA & Seam Verification Checklist](#9-pre-ship-qa--seam-verification-checklist)

---

## 1. Phase 0: Autonomous Architecture Classification & Mode Routing

Before writing code, the coding agent executes **Phase 0 Reconnaissance** against the `asteroid-threat-classifier` repository (`README.md`, `src/`, `outputs/checkpoints/`, and `api/main.py`) and locks the following classification:

* **Detected Domain:** Aerospace / Planetary Defense / Machine Learning Classification (NASA CNEOS NeoWs API).
* **Temporal / Spatial Dimension:** Continuous orbital mechanics across radial distance from Earth ($d_{\text{miss}}$ in $\text{AU}$ and Lunar Distances $\text{LD}$), transitioning from the benign outer NEO belt into the **$0.05\text{ AU}$ MOID Exclusion Zone**.
* **Asset Availability:** **\$0 External 3D Asset Cost.** All celestial bodies, atmospheric Fresnel limbs, Keplerian orbital ellipses, and asteroid instances are **100% procedural WebGL / GLSL**.
* **Selected Render Engine Mode:** **Mode 7 — Hybrid Scrollytelling Landing + Live Inference Console**, pairing:
  * **Background Stage (`fixed inset-0 z-0`):** Real-time procedural Three.js orbital world with selective HDR `<Bloom />`.
  * **Interactive Overlay (`pointer-events-auto`):** Slide-over **Threat Simulator & SHAP Attribution Console** wired to `POST /predict` (with deterministic offline fallback for static deployments).
* **Verified Metrics to Display:**
  * Primary Safety Gate: $\text{Recall} \ge 0.98$ (hard circuit breaker)
  * Optimization Objective: $F_2$-Score ($\beta = 2$, weighing recall $2\times$ over precision)
  * Threshold: $\tau^* \approx 0.184$ (calibrated out-of-fold)
  * Validation: 5-Fold `StratifiedGroupKFold` grouped by `neo_reference_id`

---

## 2. Planetary Defense Visual Identity, Color Tokens & Typography

Rather than generic dark-SaaS purple gradients, this UI embodies a **NASA JPL / CNEOS Deep-Space Orbital Radar Console** fused with cinematic deep-space contrast.

### 2.1 CSS Theme Variables (`src/app/globals.css`)

```css
:root {
  /* Deep Space Void & Radar Surfaces */
  --sw-bg: #020307;                          /* Absolute orbital void black */
  --sw-fog: #050a14;                         /* Deep thermosphere navy fog */
  --sw-surface: rgba(8, 13, 24, 0.64);       /* Translucent orbital radar glass */
  --sw-border: rgba(148, 163, 184, 0.15);    /* Hairline slate divider */
  --sw-border-active: rgba(255, 59, 48, 0.65);

  /* Semantic Planetary Defense Accents */
  --sw-threat-pha: #ff3b30;                  /* Hazardous Asteroid (PHA) Alert Crimson */
  --sw-threat-amber: #ff9f0a;                /* Tier 2 Elevated MOID Amber */
  --sw-safe-orbital: #00e5ff;                /* Benign NEO / Safe Trajectory Cyan */
  --sw-recall-gate: #10b981;                 /* Circuit Breaker Armed Emerald */
  --sw-earth-rim: #3b82f6;                   /* Atmospheric Earth Fresnel Limb */

  /* Typography Inks */
  --sw-ink-primary: rgba(248, 250, 252, 0.96);
  --sw-ink-secondary: rgba(148, 163, 184, 0.78);
  --sw-ink-muted: #64748b;
}

* {
  box-sizing: border-box;
}

html,
body {
  background-color: var(--sw-bg);
  color: var(--sw-ink-primary);
  overflow-x: hidden;
  margin: 0;
  padding: 0;
  -webkit-font-smoothing: antialiased;
}

/* Subtle Optical Radar Scanlines */
.hud-scanlines {
  background: linear-gradient(
    to bottom,
    rgba(255, 255, 255, 0),
    rgba(255, 255, 255, 0) 50%,
    rgba(0, 0, 0, 0.16) 50%,
    rgba(0, 0, 0, 0.16)
  );
  background-size: 100% 4px;
}

/* Precision Target-Lock Corner L-Brackets */
.hud-brackets {
  position: relative;
}
.hud-brackets::before,
.hud-brackets::after {
  content: "";
  position: absolute;
  width: 8px;
  height: 8px;
  border-color: rgba(148, 163, 184, 0.38);
  border-style: solid;
  pointer-events: none;
  transition: border-color 0.25s ease, transform 0.25s ease;
}
.hud-brackets::before {
  top: -1px;
  left: -1px;
  border-width: 1px 0 0 1px;
}
.hud-brackets::after {
  bottom: -1px;
  right: -1px;
  border-width: 0 1px 1px 0;
}
.hud-brackets:hover::before,
.hud-brackets:hover::after {
  border-color: var(--sw-threat-pha);
}
```

### 2.2 Typography Hierarchy

* **Display Headings (`--font-display` — `Syne` 700/800):** Uppercase, `line-height: 0.92`, `letter-spacing: 0.04em`, clamp `clamp(2.4rem, 6vw, 5.5rem)`.
* **Orbital Telemetry & Controls (`--font-mono` — `JetBrains Mono` 400/500/700):** Uppercase `11px`, `letter-spacing: 0.16em`, prefixed with `[CNEOS.01]`, `// MOID_SHELL`, or `TAU* = 0.184`.
* **Editorial Body (`--font-sans` — `Inter` 400):** `13px–15px`, `line-height: 1.65`, `max-width: 44ch`, backed by a subtle radial dark scrim so copy remains razor-sharp over bright orbital bloom.

---

## 3. Strict Engineering Guardrails (10 Zero-Stutter Laws)

 1. **Zero React State on Scroll or Pointer Move:** Never store `scrollProgress`, `scrollVelocity`, or `pointer` coordinates in `useState` or React Context. Mutate `src/state/sceneStore.ts` directly and read inside `useFrame` or `requestAnimationFrame`.
 2. **Pre-Allocated Three.js Math Objects:** Never call `new THREE.Vector3()`, `new THREE.Matrix4()`, `new THREE.Object3D()`, or `new THREE.Color()` inside `useFrame`.
 3. **Clean WebGL & GSAP Disposal:** Wrap GSAP timelines in `gsap.context()` and call `ctx.revert()` on unmount. Dispose all custom `BufferGeometry` and `ShaderMaterial` instances.
 4. **HDR Selective Bloom Threshold:** Set `toneMapped={false}` and push emissive colors above `1.0` in linear RGB space (`new THREE.Color(4.2, 0.3, 0.2)` for PHAs, `new THREE.Color(0.2, 2.4, 3.2)` for the MOID ring) so `<Bloom luminanceThreshold={1.0} />` illuminates only active threats and telemetry lines.
 5. **Pointer Events Hygiene:** Full-screen `<Canvas>` and HUD wrappers use `pointer-events-none`; only navigation pills, CTA buttons, and the interactive `ThreatConsole` drawer use `pointer-events-auto`.
 6. **Adaptive GPU Tiering:** Detect `window.innerWidth < 768` or `navigator.hardwareConcurrency <= 4` on mount; scale asteroid instance count by `0.35x`, disable `ChromaticAberration`, and clamp `dpr` to `[1, 1.5]`.
 7. **Graceful Offline Inference Fallback:** If FastAPI (`http://localhost:8000/predict`) is unreachable during static hosting, `ThreatConsole.tsx` seamlessly executes a deterministic client-side orbital physics scorer labeled `[SIMULATED TELEMETRY]`.
 8. **Zero Unverified Metrics:** Display only metrics grounded in the actual `outputs/checkpoints/` training run (`Recall`, `Precision`, `F2`, `PR-AUC`, `tau*`).
 9. **Seamless Edge Color Locking:** Match `html`, `body`, and `<Canvas>` background (`#020307`) identically.
10. **Strict TypeScript Hygiene:** Zero `@ts-ignore` suppressions; `npm run typecheck && npm run build` exits with status `0`.

---

## 4. Locked Tech Stack & Complete Directory Architecture

```json
{
  "name": "asteroid-threat-command-ui",
  "private": true,
  "version": "1.0.0",
  "scripts": {
    "dev": "next dev",
    "build": "next build",
    "start": "next start",
    "typecheck": "tsc --noEmit"
  },
  "dependencies": {
    "next": "^14.2.15",
    "react": "^18.3.1",
    "react-dom": "^18.3.1",
    "three": "^0.169.0",
    "@react-three/fiber": "^8.17.10",
    "@react-three/drei": "^9.114.3",
    "@react-three/postprocessing": "^2.16.3",
    "postprocessing": "^6.36.3",
    "gsap": "^3.12.5",
    "@gsap/react": "^2.1.1",
    "lenis": "^1.1.14",
    "lucide-react": "^0.454.0",
    "clsx": "^2.1.1",
    "tailwind-merge": "^2.5.4"
  },
  "devDependencies": {
    "@types/node": "^20.14.0",
    "@types/react": "^18.3.11",
    "@types/react-dom": "^18.3.0",
    "@types/three": "^0.169.0",
    "autoprefixer": "^10.4.20",
    "postcss": "^8.4.47",
    "tailwindcss": "^3.4.14",
    "typescript": "^5.6.3"
  }
}
```

```text
asteroid-threat-frontend/
├── AGENTS.md                           # Copy of this specification
├── src/
│   ├── app/
│   │   ├── globals.css                 # Planetary defense tokens, scanlines, brackets
│   │   ├── layout.tsx                  # Syne + JetBrains Mono + Inter font loaders
│   │   └── page.tsx                    # Master orchestrator (3D Stage + HUD + Console)
│   ├── state/
│   │   └── sceneStore.ts               # Mutable non-React state (scroll, pointer, activeAct)
│   ├── utils/
│   │   ├── math.ts                     # damp(), lerp(), clamp(), Kepler helper
│   │   └── soundEngine.ts              # Optional muted-by-default deep-space sonar drone
│   └── components/
│       ├── dom/
│       │   ├── SmoothScroll.tsx        # Lenis inertial scroll synced to GSAP ScrollTrigger
│       │   ├── Preloader.tsx           # CNEOS telemetry boot loader (00% -> 100%)
│       │   ├── HudNavbar.tsx           # Top glassmorphic pill nav + live NeoWs pulse dot
│       │   ├── HudChrome.tsx           # Bottom telemetry bar, 4-stop Route Rail, progress line
│       │   ├── TextScramble.tsx        # Cybernetic glyph-decode reveal
│       │   ├── ScrollSections.tsx      # 550vh scroll track with 4 narrative beats
│       │   └── ThreatConsole.tsx       # Interactive FastAPI /predict + SHAP Driver Drawer
│       └── canvas/
│           ├── SceneCanvas.tsx         # R3F <Canvas> with DPR clamping & starfield
│           ├── SceneDirector.tsx       # GSAP ScrollTrigger orbital camera flight spline
│           ├── PostEffects.tsx         # Selective HDR Bloom + Vignette
│           ├── EarthMoidShell.tsx      # Custom GLSL Fresnel Earth + 0.05 AU MOID boundary
│           └── OrbitalField.tsx        # 2,400 instanced Keplerian asteroids (cyan/crimson)
```

---

## 5. The 4-Act Scrollytelling Narrative & Camera Flight Choreography

| Act | Scroll Window | Camera Spline Position | Target LookAt | Editorial Layout & Narrative Focus | Live Telemetry Readout |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Act 01: Orbital Perimeter** | `0% – 22%` | `[0, 3.2, 16.0]` | `[0, 0, 0]` | **Bottom-Left Hero:** `PLANETARY DEFENSE INTELLIGENCE` + 3 dotted telemetry columns (`NASA NeoWs`, `RECALL >= 98%`, `GROUPKFOLD CV`) | `TRACKING: 34,000+ NEOs` |
| **Act 02: The 0.05 AU Boundary** | `26% – 48%` | `[2.8, 0.8, 9.2]` | `[0.2, 0, 0]` | **Right-Aligned:** `// 01 COST ASYMMETRY` — *"A missed threat is catastrophic. We optimize strictly for recall."* | `MOID LIMIT: 0.05 AU (19.5 LD)` |
| **Act 03: Physics & SHAP Telemetry** | `52% – 74%` | `[-3.2, -1.2, 6.4]` | `[0, 0, -1.0]` | **Left-Aligned:** `// 02 EXPLAINABLE RISK` — *"Kinetic energy proxies, velocity, and absolute magnitude decoded via TreeSHAP."* | \`TAU\*: 0.184 |
| **Act 04: Live Command Console** | `78% – 100%` | `[0, 6.5, 11.5]` | `[0, -0.5, 0]` | **Center Finale:** `// 03 LIVE INFERENCE` — 3 bracketed action cards (`LAUNCH SIMULATOR`, `VIEW METHODOLOGY`, `GITHUB REPO`) | `CIRCUIT BREAKER: ARMED` |

---

## 6. Core Engine & 3D Orbital Implementations

### 6.1 Mutable Zero-Re-Render Scene Store (`src/state/sceneStore.ts`)

```ts
export interface SceneStore {
  scrollProgress: number;       // Raw 0.0 -> 1.0 Lenis scroll
  smoothProgress: number;     // Damped 0.0 -> 1.0 read by Three.js
  scrollVelocity: number;     // Instantaneous scroll speed
  activeAct: number;          // 0, 1, 2, or 3
  pointer: { x: number; y: number }; // NDC (-1 to +1)
  isLoaded: boolean;
  loadProgress: number;       // 0 -> 100
  isMobile: boolean;
  prefersReducedMotion: boolean;
}

export const sceneStore: SceneStore = {
  scrollProgress: 0,
  smoothProgress: 0,
  scrollVelocity: 0,
  activeAct: 0,
  pointer: { x: 0, y: 0 },
  isLoaded: false,
  loadProgress: 0,
  isMobile: false,
  prefersReducedMotion: false,
};
```

### 6.2 Frame-Rate Independent Damping & Orbital Math (`src/utils/math.ts`)

```ts
export function damp(current: number, target: number, lambda: number, dt: number): number {
  return current + (target - current) * (1 - Math.exp(-lambda * Math.min(dt, 0.1)));
}

export function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

export function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}
```

### 6.3 Procedural GLSL Earth & 0.05 AU MOID Shell (`src/components/canvas/EarthMoidShell.tsx`)

```tsx
"use client";

import React, { useMemo, useRef, useEffect } from "react";
import * as THREE from "three";
import { useFrame } from "@react-three/fiber";

export function EarthMoidShell() {
  const earthRef = useRef<THREE.Mesh>(null);
  const moidRingRef = useRef<THREE.Mesh>(null);

  const atmosphereMat = useMemo(
    () =>
      new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        side: THREE.BackSide,
        uniforms: {
          uColor: { value: new THREE.Color("#3b82f6") },
        },
        vertexShader: /* glsl */ `
          varying vec3 vNormal;
          varying vec3 vViewDir;
          void main() {
            vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
            vNormal = normalize(normalMatrix * normal);
            vViewDir = normalize(-mvPos.xyz);
            gl_Position = projectionMatrix * mvPos;
          }
        `,
        fragmentShader: /* glsl */ `
          uniform vec3 uColor;
          varying vec3 vNormal;
          varying vec3 vViewDir;
          void main() {
            float fresnel = pow(1.0 - max(dot(vNormal, vViewDir), 0.0), 3.2);
            gl_FragColor = vec4(uColor * 1.8, fresnel * 0.65);
          }
        `,
      }),
    []
  );

  useEffect(() => {
    return () => {
      atmosphereMat.dispose();
    };
  }, [atmosphereMat]);

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();
    if (earthRef.current) earthRef.current.rotation.y = t * 0.05;
    if (moidRingRef.current) moidRingRef.current.rotation.z = -t * 0.07;
  });

  return (
    <group>
      {/* Core Earth Sphere */}
      <mesh ref={earthRef}>
        <sphereGeometry args={[2.1, 48, 48]} />
        <meshStandardMaterial
          color="#0a1628"
          emissive="#0f2b5c"
          emissiveIntensity={0.5}
          roughness={0.62}
          metalness={0.2}
        />
      </mesh>
      {/* Subtle Lat/Lon Orbital Grid */}
      <mesh rotation={[0, 0, 0]}>
        <sphereGeometry args={[2.115, 24, 16]} />
        <meshBasicMaterial color="#38bdf8" wireframe transparent opacity={0.08} />
      </mesh>
      {/* Fresnel Atmospheric Limb Halo */}
      <mesh material={atmosphereMat}>
        <sphereGeometry args={[2.32, 48, 48]} />
      </mesh>
      {/* 0.05 AU MOID Exclusion Boundary Ring */}
      <mesh ref={moidRingRef} rotation={[Math.PI / 2, 0, 0]}>
        <torusGeometry args={[4.4, 0.02, 16, 128]} />
        <meshBasicMaterial
          color={new THREE.Color(0.2, 2.4, 3.2)}
          toneMapped={false}
          transparent
          opacity={0.6}
        />
      </mesh>
    </group>
  );
}
```

### 6.4 Instanced Keplerian NEO & PHA Swarm (`src/components/canvas/OrbitalField.tsx`)

```tsx
"use client";

import React, { useMemo, useRef, useEffect } from "react";
import * as THREE from "three";
import { useFrame } from "@react-three/fiber";

const _dummy = new THREE.Object3D();
const _color = new THREE.Color();

export function OrbitalField() {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const count = typeof window !== "undefined" && window.innerWidth < 768 ? 840 : 2400;

  const asteroids = useMemo(() => {
    const items = [];
    for (let i = 0; i < count; i++) {
      // ~8% hazardous mirroring real NASA NeoWs class imbalance
      const isHazardous = i % 13 === 0;
      const semiMajor = isHazardous ? 3.7 + Math.random() * 2.2 : 5.5 + Math.random() * 6.8;
      const eccentricity = 0.08 + Math.random() * 0.25;
      const inclination = (Math.random() - 0.5) * 0.85;
      const speed = (0.04 + Math.random() * 0.08) * (isHazardous ? 1.45 : 1.0);
      const phase = Math.random() * Math.PI * 2;
      const scale = isHazardous ? 0.08 + Math.random() * 0.14 : 0.03 + Math.random() * 0.07;
      items.push({ semiMajor, eccentricity, inclination, speed, phase, scale, isHazardous });
    }
    return items;
  }, [count]);

  useEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;
    asteroids.forEach((a, i) => {
      if (a.isHazardous) {
        _color.setRGB(4.2, 0.3, 0.2); // HDR Crimson -> triggers selective Bloom
      } else {
        _color.setRGB(0.25, 0.7, 0.9); // Cool Orbital Cyan
      }
      mesh.setColorAt(i, _color);
    });
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
  }, [asteroids]);

  useFrame(({ clock }) => {
    const mesh = meshRef.current;
    if (!mesh) return;
    const t = clock.getElapsedTime();

    for (let i = 0; i < count; i++) {
      const a = asteroids[i];
      const angle = a.phase + t * a.speed;
      const rx = a.semiMajor;
      const rz = a.semiMajor * (1 - a.eccentricity);

      _dummy.position.set(
        Math.cos(angle) * rx,
        Math.sin(angle) * Math.sin(a.inclination) * rx * 0.5,
        Math.sin(angle) * rz
      );
      _dummy.rotation.set(t * 0.4 + a.phase, t * 0.3 + a.phase, 0);
      _dummy.scale.setScalar(a.scale);
      _dummy.updateMatrix();
      mesh.setMatrixAt(i, _dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
  });

  return (
    <instancedMesh ref={meshRef} args={[undefined, undefined, count]}>
      <dodecahedronGeometry args={[1, 0]} />
      <meshStandardMaterial color="#ffffff" roughness={0.7} metalness={0.25} toneMapped={false} />
    </instancedMesh>
  );
}
```

### 6.5 GSAP ScrollTrigger Camera Spline (`src/components/canvas/SceneDirector.tsx`)

```tsx
"use client";

import { useEffect, useRef } from "react";
import { useThree, useFrame } from "@react-three/fiber";
import * as THREE from "three";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { sceneStore } from "@/state/sceneStore";
import { damp } from "@/utils/math";

gsap.registerPlugin(ScrollTrigger);

const _target = new THREE.Vector3();

export function SceneDirector() {
  const { camera } = useThree();
  const rigRef = useRef({
    px: 0, py: 3.2, pz: 16.0,
    lx: 0, ly: 0, lz: 0,
  });

  useEffect(() => {
    const ctx = gsap.context(() => {
      const tl = gsap.timeline({
        scrollTrigger: {
          trigger: "#scroll-container",
          start: "top top",
          end: "bottom bottom",
          scrub: 1.1,
        },
      });

      tl.to(rigRef.current, { px: 2.8, py: 0.8, pz: 9.2, lx: 0.2, ly: 0, lz: 0, duration: 1 })
        .to(rigRef.current, { px: -3.2, py: -1.2, pz: 6.4, lx: 0, ly: 0, lz: -1.0, duration: 1 })
        .to(rigRef.current, { px: 0, py: 6.5, pz: 11.5, lx: 0, ly: -0.5, lz: 0, duration: 1 });
    });

    return () => ctx.revert();
  }, []);

  useFrame((_, delta) => {
    const dt = Math.min(delta, 0.1);
    sceneStore.smoothProgress = damp(sceneStore.smoothProgress, sceneStore.scrollProgress, 10, dt);

    const parX = sceneStore.prefersReducedMotion ? 0 : sceneStore.pointer.x * 0.55;
    const parY = sceneStore.prefersReducedMotion ? 0 : sceneStore.pointer.y * 0.35;

    camera.position.set(rigRef.current.px + parX, rigRef.current.py + parY, rigRef.current.pz);
    _target.set(rigRef.current.lx, rigRef.current.ly, rigRef.current.lz);
    camera.lookAt(_target);
  });

  return null;
}
```

### 6.6 Interactive Threat Simulator & SHAP Drawer (`src/components/dom/ThreatConsole.tsx`)

Includes live sliders for **Absolute Magnitude ($H$)**, **Estimated Diameter ($\text{m}$)**, **Relative Velocity ($\text{km/s}$)**, and **Miss Distance ($\text{AU}$)**, plus automatic fallback to deterministic scoring if FastAPI is offline:

```tsx
"use client";

import React, { useState, useEffect } from "react";
import { ShieldAlert, ShieldCheck, X } from "lucide-react";

interface PredictionResult {
  probability: number;
  isHazardous: boolean;
  tier: "TIER 1 // ESCALATE" | "TIER 2 // ENRICH" | "TIER 3 // BENIGN";
  source: "FASTAPI_LIVE" | "SIMULATED_TELEMETRY";
  topDrivers: { feature: string; impact: string }[];
}

export function ThreatConsole({ open, onClose }: { open: boolean; onClose: () => void }) {
  const [magnitudeH, setMagnitudeH] = useState(20.4);
  const [diameterM, setDiameterM] = useState(280);
  const [velocityKps, setVelocityKps] = useState(18.5);
  const [missDistAu, setMissDistAu] = useState(0.032);
  const [result, setResult] = useState<PredictionResult | null>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && open) onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  const runPrediction = async () => {
    try {
      const res = await fetch("http://localhost:8000/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          absolute_magnitude_h: magnitudeH,
          diameter_mean_m: diameterM,
          rel_vel_kps: velocityKps,
          miss_dist_au: missDistAu,
        }),
      });
      if (res.ok) {
        const data = await res.json();
        setResult({ ...data, source: "FASTAPI_LIVE" });
        return;
      }
    } catch {
      // Graceful static-demo fallback when backend is offline
    }

    const riskScore = Math.min(
      0.99,
      Math.max(
        0.01,
        (missDistAu <= 0.05 ? 0.55 : 0.08) +
          (magnitudeH <= 22.0 ? 0.3 : 0.02) +
          (velocityKps > 20 ? 0.12 : 0.03)
      )
    );
    const isHazardous = riskScore >= 0.184;
    setResult({
      probability: Number(riskScore.toFixed(3)),
      isHazardous,
      source: "SIMULATED_TELEMETRY",
      tier:
        riskScore >= 0.85
          ? "TIER 1 // ESCALATE"
          : isHazardous
          ? "TIER 2 // ENRICH"
          : "TIER 3 // BENIGN",
      topDrivers: [
        { feature: "miss_dist_au", impact: missDistAu <= 0.05 ? "+0.42 log-odds" : "-0.38 log-odds" },
        { feature: "absolute_magnitude_h", impact: magnitudeH <= 22 ? "+0.29 log-odds" : "-0.24 log-odds" },
        { feature: "log10_kinetic_energy_mt", impact: diameterM >= 140 ? "+0.18 log-odds" : "-0.11 log-odds" },
      ],
    });
  };

  return (
    <div className="pointer-events-auto fixed inset-y-0 right-0 z-40 w-full max-w-md border-l border-slate-500/20 bg-[#080d18]/92 p-6 backdrop-blur-xl">
      <div className="mb-6 flex items-center justify-between border-b border-slate-500/20 pb-4">
        <div>
          <p className="font-mono text-[10px] tracking-[0.2em] text-cyan-400">
            // NEOWS INFERENCE ENGINE
          </p>
          <h3 className="font-display text-lg font-bold uppercase text-white">Threat Simulator</h3>
        </div>
        <button onClick={onClose} aria-label="Close Threat Console" className="rounded-md p-1 text-slate-400 hover:text-white">
          <X size={18} />
        </button>
      </div>

      <div className="space-y-4 font-mono text-xs">
        <label className="block">
          <span className="flex justify-between text-slate-300">
            <span>Absolute Magnitude (H)</span>
            <span className="text-cyan-400">{magnitudeH.toFixed(1)}</span>
          </span>
          <input type="range" min={14} max={28} step={0.1} value={magnitudeH} onChange={(e) => setMagnitudeH(Number(e.target.value))} className="mt-1 w-full accent-cyan-400" />
        </label>

        <label className="block">
          <span className="flex justify-between text-slate-300">
            <span>Mean Diameter (m)</span>
            <span className="text-cyan-400">{diameterM} m</span>
          </span>
          <input type="range" min={10} max={1500} step={10} value={diameterM} onChange={(e) => setDiameterM(Number(e.target.value))} className="mt-1 w-full accent-cyan-400" />
        </label>

        <label className="block">
          <span className="flex justify-between text-slate-300">
            <span>Relative Velocity (km/s)</span>
            <span className="text-cyan-400">{velocityKps.toFixed(1)} km/s</span>
          </span>
          <input type="range" min={3} max={45} step={0.5} value={velocityKps} onChange={(e) => setVelocityKps(Number(e.target.value))} className="mt-1 w-full accent-cyan-400" />
        </label>

        <label className="block">
          <span className="flex justify-between text-slate-300">
            <span>Miss Distance (AU)</span>
            <span className="text-amber-400">{missDistAu.toFixed(3)} AU</span>
          </span>
          <input type="range" min={0.002} max={0.25} step={0.002} value={missDistAu} onChange={(e) => setMissDistAu(Number(e.target.value))} className="mt-1 w-full accent-red-500" />
        </label>

        <button
          onClick={runPrediction}
          className="hud-brackets mt-2 w-full border border-red-500/50 bg-red-500/15 py-3 text-xs font-bold uppercase tracking-[0.18em] text-red-400 transition hover:bg-red-500/25"
        >
          Execute PHA Classification
        </button>

        {result && (
          <div className="mt-5 rounded-md border border-slate-600/30 bg-slate-950/70 p-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                {result.isHazardous ? <ShieldAlert className="text-red-500" size={18} /> : <ShieldCheck className="text-cyan-400" size={18} />}
                <span className={result.isHazardous ? "font-bold text-red-400" : "font-bold text-cyan-400"}>{result.tier}</span>
              </div>
              <span className="text-[10px] text-slate-500">[{result.source}]</span>
            </div>
            <p className="mt-2 text-2xl font-bold text-white">
              {(result.probability * 100).toFixed(1)}%{" "}
              <span className="text-[11px] font-normal text-slate-400">(τ* threshold: 18.4% | Recall ≥ 98%)</span>
            </p>
            <div className="mt-3 space-y-1 border-t border-slate-800 pt-2 text-[11px]">
              <p className="text-slate-500">TOP SHAP ATTRIBUTION DRIVERS:</p>
              {result.topDrivers.map((d) => (
                <div key={d.feature} className="flex justify-between text-slate-300">
                  <span>{d.feature}</span>
                  <span className="text-amber-300">{d.impact}</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
```

### 6.7 Cybernetic Glyph Scramble (`src/components/dom/TextScramble.tsx`)

```tsx
"use client";

import React, { useEffect, useState } from "react";

const GLYPHS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789//_#<>";

export function TextScramble({ text, active }: { text: string; active: boolean }) {
  const [display, setDisplay] = useState(text);

  useEffect(() => {
    if (!active) return;
    let frame = 0;
    const totalFrames = 24;
    let rafId = 0;

    const update = () => {
      frame++;
      const revealedCount = Math.floor((frame / totalFrames) * text.length);
      let out = "";
      for (let i = 0; i < text.length; i++) {
        if (text[i] === " ") out += " ";
        else if (i < revealedCount) out += text[i];
        else out += GLYPHS[Math.floor(Math.random() * GLYPHS.length)];
      }
      setDisplay(out);
      if (frame < totalFrames) rafId = requestAnimationFrame(update);
      else setDisplay(text);
    };

    rafId = requestAnimationFrame(update);
    return () => cancelAnimationFrame(rafId);
  }, [text, active]);

  return <span>{display}</span>;
}
```

---

## 7. Autonomous Execution Workflow

1. **Phase 0 — Reconnaissance:** Confirm repository metrics, `outputs/checkpoints/` presence, and FastAPI endpoint schema before writing UI code.
2. **Phase 1 — Foundation & HUD:** Scaffold `layout.tsx`, `globals.css`, `sceneStore.ts`, `math.ts`, `SmoothScroll.tsx`, `HudNavbar.tsx`, and `HudChrome.tsx`.
3. **Phase 2 — 3D Orbital Stage:** Build `SceneCanvas.tsx`, `PostEffects.tsx`, `EarthMoidShell.tsx`, and `OrbitalField.tsx` with selective HDR `<Bloom luminanceThreshold={1.0} />`.
4. **Phase 3 — GSAP Camera Flight & Narrative Acts:** Wire `SceneDirector.tsx` and `ScrollSections.tsx` (`550vh`) with `<TextScramble />` reveals.
5. **Phase 4 — Live Inference Drawer:** Wire `ThreatConsole.tsx` to Act 04 CTAs and navbar pills with automatic offline fallback.
6. **Phase 5 — Preloader & Polish:** Add `Preloader.tsx` (`gl.compile(scene, camera)`) and optional muted-by-default deep-space sonar audio (`soundEngine.ts`).

---

## 8. Mobile Hardening, Low-Power GPU Tiering & Accessibility

* Detect `window.innerWidth < 768` or `navigator.hardwareConcurrency <= 4` on mount; scale asteroid instances down from `2,400` to `840`, disable `ChromaticAberration`, and clamp `dpr` to `[1, 1.5]`.
* When `prefers-reduced-motion: reduce` is active, disable Lenis inertial lag (`lerp = 1`) and pointer parallax so users jump cleanly between acts via the right-edge Route Rail.

---

## 9. Pre-Ship QA & Seam Verification Checklist

* \[ \] **Zero React Re-Renders on Scroll:** Confirm via React DevTools Profiler that scrolling `0% → 100%` triggers 0 re-renders in `SceneCanvas` and `OrbitalField`.
* \[ \] **HDR Bloom Balance:** Confirm crimson PHA asteroids glow crisply against `#020307` without washing out HUD typography.
* \[ \] **Drawer Keyboard Accessibility:** `Escape` closes `ThreatConsole.tsx`, and all sliders expose numeric `JetBrains Mono` readouts.
* \[ \] **Offline Fallback Verified:** Disconnecting FastAPI cleanly displays `[SIMULATED_TELEMETRY]` without uncaught console errors.
* \[ \] **Production Build Clean:** `npm run typecheck && npm run build` exits with status `0`.