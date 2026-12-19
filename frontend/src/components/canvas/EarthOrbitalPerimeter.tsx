"use client";

import { useEffect, useMemo, useRef } from "react";
import { useFrame } from "@react-three/fiber";
import * as THREE from "three";

const ATMOSPHERE_VERTEX = /* glsl */ `
  varying vec3 vNormal;
  varying vec3 vViewDir;
  void main() {
    vec4 mvPos = modelViewMatrix * vec4(position, 1.0);
    vNormal = normalize(normalMatrix * normal);
    vViewDir = normalize(-mvPos.xyz);
    gl_Position = projectionMatrix * mvPos;
  }
`;

const ATMOSPHERE_FRAGMENT = /* glsl */ `
  uniform vec3 uColor;
  uniform float uIntensity;
  varying vec3 vNormal;
  varying vec3 vViewDir;
  void main() {
    float rim = pow(1.0 - clamp(dot(normalize(vNormal), normalize(vViewDir)), 0.0, 1.0), 3.0);
    float pulse = 0.92 + 0.08 * sin(uIntensity * 0.35);
    gl_FragColor = vec4(uColor * (0.32 + rim * 1.55) * pulse, clamp(rim * 0.72, 0.0, 1.0));
  }
`;

const TICK_COUNT = 16;

function moidTicks(): Array<{ position: [number, number, number]; rotationY: number }> {
  const ticks: Array<{ position: [number, number, number]; rotationY: number }> = [];
  for (let i = 0; i < TICK_COUNT; i += 1) {
    const angle = (i / TICK_COUNT) * Math.PI * 2;
    ticks.push({
      position: [Math.cos(angle) * 4.4, 0, Math.sin(angle) * 4.4],
      rotationY: -angle,
    });
  }
  return ticks;
}

/**
 * Procedural wireframe Earth, Fresnel atmospheric limb and the 0.05 AU MOID
 * exclusion boundary. All colors are HDR linear RGB (>1) so only the rim and
 * the boundary trigger selective bloom.
 */
export function EarthOrbitalPerimeter() {
  const earthRef = useRef<THREE.Mesh>(null);
  const gridRef = useRef<THREE.Mesh>(null);
  const ringGroupRef = useRef<THREE.Group>(null);
  const outerRingRef = useRef<THREE.Mesh>(null);

  const atmosphereMaterial = useMemo(
    () =>
      new THREE.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        side: THREE.BackSide,
        uniforms: {
          uColor: { value: new THREE.Color(0.24, 0.5, 0.82) },
          uIntensity: { value: 0 },
        },
        vertexShader: ATMOSPHERE_VERTEX,
        fragmentShader: ATMOSPHERE_FRAGMENT,
      }),
    [],
  );

  const wireColor = useMemo(() => new THREE.Color(0.34, 0.56, 0.78), []);
  const moidColor = useMemo(() => new THREE.Color(0.62, 1.05, 1.24), []);
  const outerColor = useMemo(() => new THREE.Color(0.4, 0.62, 0.8), []);
  const tickColor = useMemo(() => new THREE.Color(0.72, 1.16, 1.36), []);
  const distantRingColor = useMemo(() => new THREE.Color(0.24, 0.36, 0.5), []);
  const ticks = useMemo(() => moidTicks(), []);

  useEffect(() => {
    return () => {
      atmosphereMaterial.dispose();
    };
  }, [atmosphereMaterial]);

  useFrame(({ clock }) => {
    const t = clock.getElapsedTime();
    const speed = 1;
    if (earthRef.current) earthRef.current.rotation.y = t * 0.045 * speed;
    if (gridRef.current) {
      gridRef.current.rotation.y = -t * 0.055 * speed;
      gridRef.current.rotation.x = Math.sin(t * 0.07) * 0.08;
    }
    if (ringGroupRef.current) ringGroupRef.current.rotation.y = t * 0.04 * speed;
    if (outerRingRef.current) outerRingRef.current.rotation.z = t * 0.02 * speed;
    atmosphereMaterial.uniforms.uIntensity.value = t;
  });

  return (
    <group>
      {/* Earth core, wireframe shell and Fresnel limb (tilted on its axis) */}
      <group rotation={[0, 0, 0.22]}>
        <mesh ref={earthRef}>
          <sphereGeometry args={[2.1, 64, 64]} />
          <meshStandardMaterial
            color="#182536"
            roughness={0.72}
            metalness={0.16}
            emissive="#1d344c"
            emissiveIntensity={0.42}
          />
        </mesh>

        <mesh ref={gridRef}>
          <sphereGeometry args={[2.125, 40, 24]} />
          <meshBasicMaterial
            color={wireColor}
            wireframe
            transparent
            opacity={0.17}
            depthWrite={false}
            toneMapped={false}
          />
        </mesh>

        <mesh material={atmosphereMaterial}>
          <sphereGeometry args={[2.34, 56, 56]} />
        </mesh>
      </group>

      {/* 0.05 AU MOID exclusion boundary, radius 4.4 scene units */}
      <group ref={ringGroupRef}>
        <mesh rotation={[Math.PI / 2, 0, 0]}>
          <torusGeometry args={[4.4, 0.016, 10, 180]} />
          <meshBasicMaterial color={moidColor} toneMapped={false} transparent opacity={0.92} />
        </mesh>

        <mesh rotation={[Math.PI / 2, 0, 0]}>
          <torusGeometry args={[4.64, 0.005, 8, 180]} />
          <meshBasicMaterial color={outerColor} toneMapped={false} transparent opacity={0.45} />
        </mesh>

        {ticks.map((tick, index) => (
          <mesh key={index} position={tick.position} rotation={[0, tick.rotationY, 0]}>
            <boxGeometry args={[0.022, 0.022, 0.26]} />
            <meshBasicMaterial color={tickColor} toneMapped={false} transparent opacity={0.8} />
          </mesh>
        ))}
      </group>

      {/* Distant outer reference orbit */}
      <mesh ref={outerRingRef} rotation={[Math.PI / 2, 0, 0]}>
        <torusGeometry args={[8.4, 0.007, 6, 200]} />
        <meshBasicMaterial color={distantRingColor} toneMapped={false} transparent opacity={0.55} />
      </mesh>
    </group>
  );
}
