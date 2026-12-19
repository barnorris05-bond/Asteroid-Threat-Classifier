"use client";

import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { mulberry32 } from "@/utils/math";
import { sceneStore } from "@/state/sceneStore";

const TIER_NOMINAL = 0;
const TIER_WATCHLIST = 1;
const TIER_HAZARDOUS = 2;

const HIGH_COUNT = 2400;
const LOW_POWER_FACTOR = 0.35;

/** Pre-allocated objects. Never allocate inside useFrame. */
const _dummy = new THREE.Object3D();
const _color = new THREE.Color();

interface SwarmData {
  count: number;
  /** Stride 6: semiMajor, eccentricity, inclination, speed, phase, scale. */
  orbits: Float32Array;
  tiers: Uint8Array;
}

/**
 * Deterministic instanced Keplerian swarm. Tier mix mirrors the real dataset:
 * 5.96% PHA (muted terracotta, gentle HDR bloom), ~3.5% watchlist band
 * (ochre, gentle HDR bloom), remainder nominal (sky-ice, below the bloom threshold).
 */
function buildSwarm(count: number): SwarmData {
  const random = mulberry32(0xc0ffee);
  const orbits = new Float32Array(count * 6);
  const tiers = new Uint8Array(count);
  const phaRate = 0.0596;
  const watchlistBand = 0.035;

  for (let i = 0; i < count; i += 1) {
    const roll = random();
    const tier = roll < phaRate ? TIER_HAZARDOUS : roll < phaRate + watchlistBand ? TIER_WATCHLIST : TIER_NOMINAL;
    tiers[i] = tier;

    let semiMajor: number;
    let eccentricity: number;
    let inclination: number;
    let speed: number;
    let scale: number;

    if (tier === TIER_HAZARDOUS) {
      semiMajor = 3.05 + random() * 1.85;
      eccentricity = 0.12 + random() * 0.24;
      inclination = (random() - 0.5) * 1.45;
      speed = (0.075 + random() * 0.075) * 1.45;
      scale = 0.04 + random() * 0.062;
    } else if (tier === TIER_WATCHLIST) {
      semiMajor = 3.6 + random() * 1.6;
      eccentricity = 0.1 + random() * 0.22;
      inclination = (random() - 0.5) * 1.15;
      speed = (0.065 + random() * 0.07) * 1.2;
      scale = 0.028 + random() * 0.038;
    } else {
      semiMajor = 5.0 + random() * 4.4;
      eccentricity = 0.06 + random() * 0.26;
      inclination = (random() - 0.5) * 0.85;
      speed = 0.042 + random() * 0.08;
      scale = 0.017 + random() * 0.03;
    }

    const base = i * 6;
    orbits[base] = semiMajor;
    orbits[base + 1] = eccentricity;
    orbits[base + 2] = inclination;
    orbits[base + 3] = speed;
    orbits[base + 4] = random() * Math.PI * 2;
    orbits[base + 5] = scale;
  }

  return { count, orbits, tiers };
}

export function NeoSwarm({ lowPower }: { lowPower: boolean }) {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const count = lowPower ? Math.round(HIGH_COUNT * LOW_POWER_FACTOR) : HIGH_COUNT;
  const swarm = useMemo(() => buildSwarm(count), [count]);

  useLayoutEffect(() => {
    const mesh = meshRef.current;
    if (!mesh) return;

    for (let i = 0; i < swarm.count; i += 1) {
      const tier = swarm.tiers[i];
      if (tier === TIER_HAZARDOUS) {
        _color.setRGB(1.9, 0.44, 0.38); // muted HDR terracotta
      } else if (tier === TIER_WATCHLIST) {
        _color.setRGB(1.5, 0.84, 0.28); // warm HDR ochre
      } else {
        _color.setRGB(0.36, 0.62, 0.76); // calm sky-ice, under bloom threshold
      }
      mesh.setColorAt(i, _color);
    }
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.computeBoundingSphere();
  }, [swarm]);

  useEffect(() => {
    return () => {
      // Geometry and material are created by JSX and disposed by R3F.
      if (meshRef.current) meshRef.current.dispose();
    };
  }, []);

  useFrame(({ clock }) => {
    const mesh = meshRef.current;
    if (!mesh) return;

    const elapsed = clock.getElapsedTime();
    const motion = sceneStore.prefersReducedMotion ? 0.12 : 1;
    const t = elapsed * motion;
    const orbits = swarm.orbits;

    for (let i = 0; i < swarm.count; i += 1) {
      const base = i * 6;
      const semiMajor = orbits[base];
      const eccentricity = orbits[base + 1];
      const inclination = orbits[base + 2];
      const speed = orbits[base + 3];
      const phase = orbits[base + 4];
      const scale = orbits[base + 5];

      const angle = phase + t * speed;
      const rx = semiMajor;
      const rz = semiMajor * (1 - eccentricity);
      const sinAngle = Math.sin(angle);

      _dummy.position.set(
        Math.cos(angle) * rx,
        sinAngle * Math.sin(inclination) * rx * 0.42 + Math.sin(t * 0.35 + phase) * 0.05,
        sinAngle * rz,
      );
      _dummy.rotation.set(t * 0.35 + phase, t * 0.28 + phase, 0);
      _dummy.scale.setScalar(scale);
      _dummy.updateMatrix();
      mesh.setMatrixAt(i, _dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
  });

  return (
    <instancedMesh
      key={count}
      ref={meshRef}
      args={[undefined, undefined, count]}
      frustumCulled={false}
      castShadow={false}
      receiveShadow={false}
    >
      <dodecahedronGeometry args={[1, 0]} />
      <meshBasicMaterial color="#ffffff" toneMapped={false} />
    </instancedMesh>
  );
}
