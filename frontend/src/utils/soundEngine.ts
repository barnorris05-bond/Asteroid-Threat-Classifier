/**
 * Optional deep-space sonar drone. Muted by default.
 * AudioContext is created only after an explicit user action.
 */

let ctx: AudioContext | null = null;
let master: GainNode | null = null;
let voices: OscillatorNode[] = [];
let lfo: OscillatorNode | null = null;
let active = false;

function buildGraph(): void {
  const AudioCtor: typeof AudioContext | undefined =
    window.AudioContext ??
    (window as typeof window & { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
  if (!AudioCtor) return;

  ctx = new AudioCtor();
  master = ctx.createGain();
  master.gain.value = 0;
  master.connect(ctx.destination);

  const filter = ctx.createBiquadFilter();
  filter.type = "lowpass";
  filter.frequency.value = 420;
  filter.Q.value = 0.7;
  filter.connect(master);

  const specs: Array<{ freq: number; type: OscillatorType; gain: number }> = [
    { freq: 55, type: "sine", gain: 0.5 },
    { freq: 82.5, type: "sine", gain: 0.22 },
    { freq: 110.4, type: "triangle", gain: 0.08 },
  ];

  voices = specs.map((spec) => {
    const osc = ctx!.createOscillator();
    const gain = ctx!.createGain();
    osc.type = spec.type;
    osc.frequency.value = spec.freq;
    gain.gain.value = spec.gain;
    osc.connect(gain);
    gain.connect(filter);
    osc.start();
    return osc;
  });

  // Slow amplitude swell, like a sonar ping that never resolves.
  lfo = ctx.createOscillator();
  const lfoGain = ctx.createGain();
  lfo.frequency.value = 0.08;
  lfoGain.gain.value = 0.012;
  lfo.connect(lfoGain);
  lfoGain.connect(master.gain);
  lfo.start();
}

export function isSoundActive(): boolean {
  return active;
}

export async function enableSound(): Promise<void> {
  if (active) return;
  if (!ctx) buildGraph();
  if (!ctx || !master) return;
  try {
    if (ctx.state === "suspended") await ctx.resume();
  } catch {
    return;
  }
  const now = ctx.currentTime;
  master.gain.cancelScheduledValues(now);
  master.gain.setValueAtTime(Math.max(master.gain.value, 0), now);
  master.gain.linearRampToValueAtTime(0.055, now + 1.2);
  active = true;
}

export function disableSound(): void {
  if (!active || !ctx || !master) return;
  const now = ctx.currentTime;
  master.gain.cancelScheduledValues(now);
  master.gain.setValueAtTime(master.gain.value, now);
  master.gain.linearRampToValueAtTime(0, now + 0.4);
  active = false;
}

export async function toggleSound(): Promise<boolean> {
  if (active) {
    disableSound();
    return false;
  }
  await enableSound();
  return active;
}

export function disposeSound(): void {
  voices.forEach((osc) => {
    try {
      osc.stop();
    } catch {
      // Already stopped.
    }
    osc.disconnect();
  });
  voices = [];
  if (lfo) {
    try {
      lfo.stop();
    } catch {
      // Already stopped.
    }
    lfo.disconnect();
    lfo = null;
  }
  if (ctx) {
    void ctx.close().catch(() => undefined);
    ctx = null;
  }
  master = null;
  active = false;
}
