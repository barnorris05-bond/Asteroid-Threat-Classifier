"use client";

import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";
import { sceneStore } from "@/state/sceneStore";
import { lerp, mulberry32 } from "@/utils/math";

const PARTICLES_HIGH = 950;
const PARTICLES_LOW = Math.round(PARTICLES_HIGH * 0.35);

const POINTS_VERTEX = /* glsl */ `
  uniform float uTime;
  uniform float uPixelRatio;
  attribute float aSeed;
  varying float vAlpha;

  void main() {
    vec3 p = position;
    // Particle-dissolve drift: each grain drifts and shimmers on its own phase.
    p.x += cos(uTime * 0.42 + aSeed * 31.0) * 0.18;
    p.y += sin(uTime * 0.55 + aSeed * 19.0) * 0.24;
    p.z += sin(uTime * 0.36 + aSeed * 47.0) * 0.14;

    vec4 mv = modelViewMatrix * vec4(p, 1.0);
    gl_Position = projectionMatrix * mv;
    float size = 1.5 + 2.5 * fract(aSeed * 7.13);
    gl_PointSize = size * uPixelRatio * (14.0 / max(1.0, -mv.z));
    vAlpha = 0.22 + 0.78 * pow(0.5 + 0.5 * sin(uTime * 1.5 + aSeed * 40.0), 3.0);
  }
`;

const POINTS_FRAGMENT = /* glsl */ `
  uniform vec3 uColor;
  uniform float uOpacity;
  varying float vAlpha;

  void main() {
    vec2 c = gl_PointCoord - 0.5;
    float d = length(c);
    if (d > 0.5) discard;
    float core = smoothstep(0.5, 0.04, d);
    gl_FragColor = vec4(uColor * (0.62 + core * 1.25), core * vAlpha * uOpacity);
  }
`;

const PLANE_VERTEX = /* glsl */ `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const PLANE_FRAGMENT = /* glsl */ `
  uniform vec3 uColor;
  uniform float uTime;
  varying vec2 vUv;

  float gridLine(float coord, float cells) {
    float f = fract(coord * cells);
    float dist = min(f, 1.0 - f);
    return 1.0 - smoothstep(0.0, 0.045, dist);
  }

  void main() {
    float grid = max(gridLine(vUv.x, 16.0), gridLine(vUv.y, 16.0));
    float sweepPos = fract(uTime * 0.09 + 0.18);
    float sweep = exp(-pow((vUv.y - sweepPos) * 9.0, 2.0));
    float edgeX = smoothstep(0.0, 0.14, vUv.x) * (1.0 - smoothstep(0.86, 1.0, vUv.x));
    float edgeY = smoothstep(0.0, 0.12, vUv.y) * (1.0 - smoothstep(0.88, 1.0, vUv.y));
    float window = edgeX * edgeY;

    float intensity = grid * 0.18 + sweep * 0.56 + 0.02;
    float alpha = window * (grid * 0.14 + sweep * 0.17 + 0.015);
    vec3 color = uColor * (0.38 + intensity * 1.1);
    gl_FragColor = vec4(color, alpha);
  }
`;

interface ScannerBuffers {
  positions: Float32Array;
  seeds: Float32Array;
}

function buildParticles(count: number): ScannerBuffers {
  const random = mulberry32(0x5ca77e4);
  const positions = new Float32Array(count * 3);
  const seeds = new Float32Array(count);

  for (let i = 0; i < count; i += 1) {
    const base = i * 3;
    positions[base] = (random() - 0.5) * 6.2;
    positions[base + 1] = (random() - 0.5) * 6.0;
    positions[base + 2] = (random() - 0.5) * 2.0;
    seeds[i] = random();
  }
  return { positions, seeds };
}

/**
 * Scroll-synced survey plane with a soft particle-dissolve cloud.
 * The group sweeps across the MOID shell as sceneStore.smoothProgress goes 0 -> 1.
 */
export function ParticleDissolveScanner({ lowPower }: { lowPower: boolean }) {
  const groupRef = useRef<THREE.Group>(null);
  const count = lowPower ? PARTICLES_LOW : PARTICLES_HIGH;
  const buffers = useMemo(() => buildParticles(count), [count]);

  const pointsUniforms = useMemo(
    () => ({
      uTime: { value: 0 },
      uPixelRatio: { value: 1 },
      uColor: { value: new THREE.Color(0.5, 0.82, 1.02) },
      uOpacity: { value: lowPower ? 0.3 : 0.38 },
    }),
    [lowPower],
  );

  const planeUniforms = useMemo(
    () => ({
      uTime: { value: 0 },
      uColor: { value: new THREE.Color(0.42, 0.66, 0.82) },
    }),
    [],
  );

  const pointsMaterial = useMemo(
    () =>
      new THREE.ShaderMaterial({
        uniforms: pointsUniforms,
        vertexShader: POINTS_VERTEX,
        fragmentShader: POINTS_FRAGMENT,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
    [pointsUniforms],
  );

  const planeMaterial = useMemo(
    () =>
      new THREE.ShaderMaterial({
        uniforms: planeUniforms,
        vertexShader: PLANE_VERTEX,
        fragmentShader: PLANE_FRAGMENT,
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
        blending: THREE.AdditiveBlending,
      }),
    [planeUniforms],
  );

  useEffect(() => {
    return () => {
      pointsMaterial.dispose();
      planeMaterial.dispose();
    };
  }, [pointsMaterial, planeMaterial]);

  useFrame(({ clock, gl }) => {
    const t = clock.getElapsedTime();
    pointsUniforms.uTime.value = t;
    pointsUniforms.uPixelRatio.value = gl.getPixelRatio();
    planeUniforms.uTime.value = t;

    const group = groupRef.current;
    if (!group) return;

    const smooth = sceneStore.prefersReducedMotion ? sceneStore.scrollProgress : sceneStore.smoothProgress;
    const x = lerp(-6.0, 6.0, smooth) + Math.sin(t * 0.24) * 0.3;
    const y = Math.sin(smooth * Math.PI * 2.0) * 1.0 + Math.sin(t * 0.31) * 0.12;
    const z = -0.45 + Math.sin(t * 0.27) * 0.55;

    group.position.set(x, y, z);
    group.rotation.y = -0.46 + Math.sin(t * 0.17) * 0.2;
    group.rotation.z = Math.sin(t * 0.11) * 0.055;
  });

  return (
    <group ref={groupRef} position={[-6.0, 0, -0.45]}>
      <mesh material={planeMaterial} frustumCulled={false}>
        <planeGeometry args={[6.2, 6.2, 1, 1]} />
      </mesh>

      <points material={pointsMaterial} frustumCulled={false}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[buffers.positions, 3]} />
          <bufferAttribute attach="attributes-aSeed" args={[buffers.seeds, 1]} />
        </bufferGeometry>
      </points>
    </group>
  );
}
