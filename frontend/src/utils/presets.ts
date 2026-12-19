import type { TelemetryInput } from "@/utils/api";

export type PresetKey = "benign" | "watchlist" | "hazardous";

export interface Preset {
  key: PresetKey;
  label: string;
  note: string;
  input: TelemetryInput;
}

/**
 * Presets verified against the live FastAPI /predict endpoint after the v2
 * upgrade. Orbital elements are optional in the API but supplied here so each
 * preset shows a realistic close approach.
 *
 * Live calibrated results (v2 threshold 0.160714, watchlist 0.080357):
 * - benign    -> probability 0.000000, NOMINAL  (TIER 3 // BENIGN)
 * - watchlist -> probability 0.156250, WATCHLIST (TIER 2 // ENRICH)
 * - hazardous -> probability 1.000000, HAZARDOUS (TIER 1 // ESCALATE)
 */
export const PRESETS: Record<PresetKey, Preset> = {
  benign: {
    key: "benign",
    label: "Benign",
    note: "Small, distant, slow; wide orbit",
    input: {
      absolute_magnitude_h: 27.0,
      diameter_mean_m: 25,
      rel_vel_kps: 6.0,
      miss_dist_au: 0.35,
      moid_au: 0.22,
      eccentricity: 0.32,
      perihelion_au: 1.05,
      inclination_deg: 5.5,
    },
  },
  watchlist: {
    key: "watchlist",
    label: "Watchlist",
    note: "Between half-threshold and tau*",
    input: {
      absolute_magnitude_h: 22.1,
      diameter_mean_m: 80,
      rel_vel_kps: 17.0,
      miss_dist_au: 0.075,
      moid_au: 0.03,
      eccentricity: 0.42,
      perihelion_au: 0.91,
      inclination_deg: 7.0,
    },
  },
  hazardous: {
    key: "hazardous",
    label: "Hazardous",
    note: "Large, close, fast; low MOID orbit",
    input: {
      absolute_magnitude_h: 20.4,
      diameter_mean_m: 280,
      rel_vel_kps: 18.5,
      miss_dist_au: 0.032,
      moid_au: 0.018,
      eccentricity: 0.51,
      perihelion_au: 0.82,
      inclination_deg: 9.4,
    },
  },
};

export const DEFAULT_TELEMETRY: TelemetryInput = PRESETS.hazardous.input;

export const TELEMETRY_BOUNDS = {
  h: { min: 10, max: 35, step: 0.1 },
  diameter: { min: 5, max: 3000, step: 5 },
  velocity: { min: 1, max: 70, step: 0.5 },
  miss: { min: 0.001, max: 0.4, step: 0.001 },
  moid: { min: 0.001, max: 0.4, step: 0.001 },
  eccentricity: { min: 0, max: 0.9, step: 0.01 },
  perihelion: { min: 0.3, max: 1.3, step: 0.01 },
  inclination: { min: 0, max: 60, step: 0.1 },
} as const;

export const FEATURE_LABELS: Record<string, string> = {
  absolute_magnitude_h: "Absolute magnitude H",
  log_kinetic_energy_mt: "Kinetic energy (log Mt)",
  diam_mean_km: "Mean diameter",
  miss_distance_au: "Miss distance",
  diam_spread_km: "Diameter spread",
  velocity_to_lunar_dist: "Velocity / lunar distance",
  rel_velocity_kps: "Relative velocity",
  log_miss_au: "Miss distance (log AU)",
  log_diam_km: "Diameter (log km)",
  log_miss_km: "Miss distance (log km)",
  moid_au: "Earth MOID",
  log_moid_au: "Earth MOID (log AU)",
  eccentricity: "Eccentricity",
  inclination_deg: "Inclination",
  perihelion_au: "Perihelion distance",
  semi_major_axis_au: "Semi-major axis",
  aphelion_au: "Aphelion distance",
  orbital_period_y: "Orbital period",
};

export const FEATURE_SHORT_LABELS: Record<string, string> = {
  absolute_magnitude_h: "Absolute magnitude H",
  log_kinetic_energy_mt: "Kinetic energy",
  diam_mean_km: "Mean diameter",
  miss_distance_au: "Miss distance",
  diam_spread_km: "Diameter spread",
  velocity_to_lunar_dist: "Velocity / lunar dist.",
  rel_velocity_kps: "Relative velocity",
  log_miss_au: "Miss distance (log AU)",
  log_diam_km: "Diameter (log km)",
  log_miss_km: "Miss distance (log km)",
  moid_au: "Earth MOID",
  log_moid_au: "Earth MOID (log AU)",
  eccentricity: "Eccentricity",
  inclination_deg: "Inclination",
  perihelion_au: "Perihelion",
  semi_major_axis_au: "Semi-major axis",
  aphelion_au: "Aphelion",
  orbital_period_y: "Orbital period",
};
