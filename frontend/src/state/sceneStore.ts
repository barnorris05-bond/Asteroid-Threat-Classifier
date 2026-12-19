/**
 * Mutable, non-React scene state.
 * Scroll and pointer handlers write here. Three.js reads it inside useFrame.
 * Never mirror these fields in useState or React context.
 */
export interface SceneStore {
  /** Raw 0..1 page scroll progress. */
  scrollProgress: number;
  /** Damped 0..1 progress read by the 3D stage. */
  smoothProgress: number;
  /** Instantaneous scroll speed (normalized). */
  scrollVelocity: number;
  /** Active scroll act: 0, 1, 2, or 3. */
  activeAct: number;
  /** Pointer position in normalized device coordinates (-1..1). */
  pointer: { x: number; y: number };
  isLoaded: boolean;
  /** Scene boot progress 0..100. */
  loadProgress: number;
  isMobile: boolean;
  lowPower: boolean;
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
  lowPower: false,
  prefersReducedMotion: false,
};

export const ACT_COUNT = 4;

/** Scroll windows shared by SmoothScroll and the HUD (0..1). */
export const ACT_THRESHOLDS = [0.22, 0.48, 0.74] as const;

export const ACT_LABELS = [
  { index: "01", name: "Orbital neighborhood", readout: "36,996 near-Earth objects tracked" },
  { index: "02", name: "The cost of a miss", readout: "PHA boundary · MOID ≤ 0.05 AU" },
  { index: "03", name: "Reading the model", readout: "TreeSHAP · log-odds contributions" },
  { index: "04", name: "Live inference", readout: "Calibrated model · decision threshold" },
] as const;

export function actFromProgress(progress: number): number {
  if (progress < ACT_THRESHOLDS[0]) return 0;
  if (progress < ACT_THRESHOLDS[1]) return 1;
  if (progress < ACT_THRESHOLDS[2]) return 2;
  return 3;
}

export function updatePointerFromEvent(clientX: number, clientY: number): void {
  const width = window.innerWidth || 1;
  const height = window.innerHeight || 1;
  sceneStore.pointer.x = (clientX / width) * 2 - 1;
  sceneStore.pointer.y = -((clientY / height) * 2 - 1);
}
