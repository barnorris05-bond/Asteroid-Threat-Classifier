"use client";

import { useMemo } from "react";
import { Bloom, ChromaticAberration, EffectComposer, ToneMapping, Vignette } from "@react-three/postprocessing";
import { BlendFunction, ToneMappingMode } from "postprocessing";
import * as THREE from "three";

/**
 * Restrained selective HDR bloom + ACES tone mapping + vignette.
 * Bloom only sees linear RGB above 1.0, so PHA terracotta and MOID sky-ice read
 * as delicate chart markers while the Earth core stays crisp.
 * Chromatic aberration is disabled on low-power devices.
 */
export function PostEffects({ lowPower }: { lowPower: boolean }) {
  const chromaOffset = useMemo(() => new THREE.Vector2(0.00024, 0.00024), []);
  const multisampling = lowPower ? 0 : 2;

  if (lowPower) {
    return (
      <EffectComposer multisampling={multisampling}>
        <Bloom
          intensity={0.45}
          luminanceThreshold={1.0}
          luminanceSmoothing={0.25}
          mipmapBlur
          radius={0.5}
        />
        <ToneMapping mode={ToneMappingMode.ACES_FILMIC} />
        <Vignette eskil={false} offset={0.28} darkness={0.55} blendFunction={BlendFunction.NORMAL} />
      </EffectComposer>
    );
  }

  return (
    <EffectComposer multisampling={multisampling}>
      <Bloom
        intensity={0.45}
        luminanceThreshold={1.0}
        luminanceSmoothing={0.25}
        mipmapBlur
        radius={0.52}
      />
      <ChromaticAberration
        offset={chromaOffset}
        radialModulation={false}
        modulationOffset={0}
        blendFunction={BlendFunction.NORMAL}
      />
      <ToneMapping mode={ToneMappingMode.ACES_FILMIC} />
      <Vignette eskil={false} offset={0.28} darkness={0.6} blendFunction={BlendFunction.NORMAL} />
    </EffectComposer>
  );
}
