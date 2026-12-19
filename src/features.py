"""Validation, feature engineering and EDA for close-approach telemetry + orbit.

v2 feature set (Mode B): the ten close-approach telemetry features plus orbital
elements taken from the JPL Small-Body Database (MOID, eccentricity, inclination,
perihelion distance) and derived geometry (semi-major axis, aphelion distance,
orbital period, log MOID). Orbital inputs are optional at inference time and are
filled with training medians when absent, so v1 telemetry-only payloads remain
valid. Identifiers (``neo_reference_id``) and the target never enter the matrix.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.utils import config_paths, ensure_project_dirs, get_logger, load_config, write_json

TELEMETRY_FEATURE_COLUMNS = [
    "absolute_magnitude_h",
    "diam_mean_km",
    "diam_spread_km",
    "log_diam_km",
    "rel_velocity_kps",
    "miss_distance_au",
    "log_miss_au",
    "log_miss_km",
    "log_kinetic_energy_mt",
    "velocity_to_lunar_dist",
]

ORBITAL_FEATURE_COLUMNS = [
    "moid_au",
    "log_moid_au",
    "eccentricity",
    "inclination_deg",
    "perihelion_au",
    "semi_major_axis_au",
    "aphelion_au",
    "orbital_period_y",
]

FEATURE_COLUMNS = TELEMETRY_FEATURE_COLUMNS + ORBITAL_FEATURE_COLUMNS

# Raw orbital inputs accepted (optionally) from the API; the rest are derived.
ORBITAL_INPUT_COLUMNS = ["moid_au", "eccentricity", "perihelion_au", "inclination_deg"]

# Training-median fallback values (from the real JPL/CAD+SBDB dataset). The API
# replaces these with the medians saved in models/threshold.json.
DEFAULT_ORBITAL_DEFAULTS = {
    "moid_au": 0.0229,
    "eccentricity": 0.4478,
    "perihelion_au": 0.962,
    "inclination_deg": 8.38,
}

RAW_REQUIRED_COLUMNS = [
    "neo_reference_id",
    "name",
    "close_approach_date",
    "absolute_magnitude_h",
    "diam_min_km",
    "diam_max_km",
    "rel_velocity_kps",
    "miss_distance_au",
    "miss_distance_lunar",
    "miss_distance_km",
    "orbiting_body",
    "is_hazardous",
]

RAW_NUMERIC_COLUMNS = [
    "absolute_magnitude_h",
    "diam_min_km",
    "diam_max_km",
    "rel_velocity_kps",
    "miss_distance_au",
    "miss_distance_lunar",
    "miss_distance_km",
]

DEFAULT_PHYSICS = {
    "mean_density_kg_m3": 2600.0,
    "joules_per_mt_tnt": 4.184e15,
    "au_km": 149597870.7,
    "lunar_distance_km": 384400.0,
    "albedo_min": 0.05,
    "albedo_max": 0.25,
    "diameter_constant_km": 1329.0,
}

DEFAULT_BOUNDS = {
    "absolute_magnitude_min": 10.0,
    "absolute_magnitude_max": 35.0,
    "rel_velocity_max_kps": 100.0,
    "miss_distance_min_au": 1.0e-7,
    "miss_distance_max_au": 1.0,
    "orbiting_body": "Earth",
}


def get_physics(physics: dict[str, Any] | None = None) -> dict[str, float]:
    """Merge physics constants with defaults."""
    merged = dict(DEFAULT_PHYSICS)
    if physics:
        merged.update({key: float(value) for key, value in physics.items()})
    return merged


def telemetry_to_raw_row(
    absolute_magnitude_h: float,
    diameter_mean_m: float,
    rel_vel_kps: float,
    miss_dist_au: float,
    *,
    moid_au: float | None = None,
    eccentricity: float | None = None,
    perihelion_au: float | None = None,
    inclination_deg: float | None = None,
    physics: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Convert API telemetry (and optional orbital elements) into one raw row.

    The diameter spread uses the CNEOS albedo range (0.05-0.25), which gives a
    constant ``diam_max / diam_min`` ratio of sqrt(5). The mean diameter is kept
    exactly as supplied so the caller's telemetry is respected. Optional orbital
    fields left as None are imputed later with training medians.
    """
    ph = get_physics(physics)
    ratio = math.sqrt(ph["albedo_max"] / ph["albedo_min"])
    mean_km = float(diameter_mean_m) / 1000.0
    diam_min_km = 2.0 * mean_km / (1.0 + ratio)
    diam_max_km = ratio * diam_min_km
    miss_km = float(miss_dist_au) * ph["au_km"]
    return pd.DataFrame(
        [
            {
                "absolute_magnitude_h": float(absolute_magnitude_h),
                "diam_min_km": diam_min_km,
                "diam_max_km": diam_max_km,
                "rel_velocity_kps": float(rel_vel_kps),
                "miss_distance_au": float(miss_dist_au),
                "miss_distance_lunar": miss_km / ph["lunar_distance_km"],
                "miss_distance_km": miss_km,
                "moid_au": np.nan if moid_au is None else float(moid_au),
                "eccentricity": np.nan if eccentricity is None else float(eccentricity),
                "perihelion_au": np.nan if perihelion_au is None else float(perihelion_au),
                "inclination_deg": np.nan if inclination_deg is None else float(inclination_deg),
            }
        ]
    )


def build_physical_features(
    df: pd.DataFrame,
    physics: dict[str, Any] | None = None,
    orbital_defaults: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Engineer the v2 physical + orbital feature matrix. Raises ValueError on non-finite values.

    Orbital inputs are optional in the input frame. Missing (or absent) values are
    filled with ``orbital_defaults`` (training medians) before geometry is derived.
    """
    ph = get_physics(physics)
    work = df.copy()
    for column in RAW_NUMERIC_COLUMNS:
        if column not in work.columns:
            raise KeyError(f"Missing required column: {column}")
        work[column] = pd.to_numeric(work[column], errors="coerce")

    out = pd.DataFrame(index=work.index)
    out["absolute_magnitude_h"] = work["absolute_magnitude_h"].astype(float)
    out["diam_mean_km"] = 0.5 * (work["diam_min_km"] + work["diam_max_km"])
    out["diam_spread_km"] = work["diam_max_km"] - work["diam_min_km"]
    out["log_diam_km"] = np.log10(np.maximum(out["diam_mean_km"], 1e-6))
    out["rel_velocity_kps"] = work["rel_velocity_kps"].astype(float)
    out["miss_distance_au"] = work["miss_distance_au"].astype(float)
    out["log_miss_au"] = np.log10(np.maximum(work["miss_distance_au"], 1e-6))
    out["log_miss_km"] = np.log10(np.maximum(work["miss_distance_km"], 1.0))

    radius_m = out["diam_mean_km"].to_numpy(dtype=float) * 1000.0 / 2.0
    mass_kg = ph["mean_density_kg_m3"] * (4.0 / 3.0) * np.pi * radius_m**3
    velocity_mps = out["rel_velocity_kps"].to_numpy(dtype=float) * 1000.0
    energy_joules = 0.5 * mass_kg * velocity_mps**2
    out["log_kinetic_energy_mt"] = np.log10(np.maximum(energy_joules / ph["joules_per_mt_tnt"], 1e-9))

    out["velocity_to_lunar_dist"] = work["rel_velocity_kps"] / (work["miss_distance_lunar"] + 1e-3)

    # Orbital elements: optional inputs imputed with training medians, then derived geometry.
    defaults = dict(DEFAULT_ORBITAL_DEFAULTS)
    if orbital_defaults:
        defaults.update({
            key: float(value) for key, value in orbital_defaults.items() if key in ORBITAL_INPUT_COLUMNS
        })

    def _orbital_input(column: str) -> pd.Series:
        if column in work.columns:
            series = pd.to_numeric(work[column], errors="coerce")
            series = series.replace([np.inf, -np.inf], np.nan)
        else:
            series = pd.Series(np.nan, index=work.index, dtype=float)
        return series.fillna(float(defaults[column])).astype(float)

    moid = _orbital_input("moid_au").clip(lower=1.0e-7)
    eccentricity = _orbital_input("eccentricity").clip(lower=0.0, upper=0.999)
    perihelion = _orbital_input("perihelion_au").clip(lower=1.0e-3)
    inclination = _orbital_input("inclination_deg").clip(lower=0.0, upper=180.0)
    semi_major = perihelion / (1.0 - eccentricity)

    out["moid_au"] = moid
    out["log_moid_au"] = np.log10(moid)
    out["eccentricity"] = eccentricity
    out["inclination_deg"] = inclination
    out["perihelion_au"] = perihelion
    out["semi_major_axis_au"] = semi_major
    out["aphelion_au"] = semi_major * (1.0 + eccentricity)
    out["orbital_period_y"] = np.sqrt(np.maximum(semi_major, 1e-9) ** 3)

    out = out[FEATURE_COLUMNS]
    if not np.isfinite(out.to_numpy(dtype=float)).all():
        raise ValueError("Feature matrix contains NaN or infinite values")
    return out


def validate_close_approach_frame(
    df: pd.DataFrame,
    bounds: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Apply the schema/physics gate, drop invalid rows and remove duplicates.

    Returns ``(clean, rejected, report)``. ``clean`` has typed columns and a
    fresh RangeIndex. ``rejected`` keeps the original rows plus a ``reject_reason``.
    """
    cfg = dict(DEFAULT_BOUNDS)
    if bounds:
        cfg.update(bounds)
    missing = [column for column in RAW_REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Flat table is missing required columns: {missing}")

    work = df.copy()
    for column in RAW_NUMERIC_COLUMNS:
        work[column] = pd.to_numeric(work[column], errors="coerce")
    work["is_hazardous_raw"] = work["is_hazardous"]
    work["is_hazardous"] = pd.to_numeric(work["is_hazardous"], errors="coerce")
    work["neo_reference_id"] = work["neo_reference_id"].astype(str)
    work["orbiting_body"] = work["orbiting_body"].astype(str)
    work["close_approach_date"] = work["close_approach_date"].astype(str)
    work["_parsed_date"] = pd.to_datetime(work["close_approach_date"], format="%Y-%m-%d", errors="coerce")

    reasons = pd.Series("", index=work.index, dtype="object")

    def flag(mask: pd.Series, reason: str) -> None:
        mask = mask.fillna(True).astype(bool) & (reasons == "")
        reasons.loc[mask] = reason

    critical = RAW_NUMERIC_COLUMNS + ["is_hazardous"]
    flag(work["neo_reference_id"].str.strip().eq("") | work["neo_reference_id"].eq("nan"), "missing_identifier")
    flag(work["_parsed_date"].isna(), "invalid_date")
    flag(work[critical].isna().any(axis=1), "missing_or_non_numeric_field")
    flag(
        (work["absolute_magnitude_h"] < float(cfg["absolute_magnitude_min"]))
        | (work["absolute_magnitude_h"] > float(cfg["absolute_magnitude_max"])),
        "magnitude_out_of_bounds",
    )
    flag(
        (work["rel_velocity_kps"] <= 0) | (work["rel_velocity_kps"] > float(cfg["rel_velocity_max_kps"])),
        "velocity_out_of_bounds",
    )
    flag(
        (work["miss_distance_au"] < float(cfg["miss_distance_min_au"]))
        | (work["miss_distance_au"] > float(cfg["miss_distance_max_au"]))
        | (work["miss_distance_km"] <= 0)
        | (work["miss_distance_lunar"] <= 0),
        "miss_distance_out_of_bounds",
    )
    flag(
        (work["diam_min_km"] <= 0) | (work["diam_max_km"] <= 0) | (work["diam_max_km"] < work["diam_min_km"]),
        "diameter_out_of_bounds",
    )
    flag(~work["is_hazardous"].isin([0, 1]), "invalid_target")
    flag(work["orbiting_body"].str.strip().str.lower() != str(cfg["orbiting_body"]).lower(), "non_earth_body")

    invalid_mask = reasons != ""
    rejected_frame = work.loc[invalid_mask].drop(columns=["_parsed_date"]).copy()
    rejected_frame["reject_reason"] = reasons.loc[invalid_mask]
    rejected_frame = rejected_frame.drop(columns=["is_hazardous_raw"], errors="ignore")

    clean = work.loc[~invalid_mask].copy()
    before_dedupe = len(clean)
    clean = clean.drop_duplicates(subset=["neo_reference_id", "close_approach_date"], keep="first")
    duplicates_removed = before_dedupe - len(clean)

    clean["is_hazardous"] = clean["is_hazardous"].astype(int)
    clean["close_approach_date"] = clean["_parsed_date"].dt.strftime("%Y-%m-%d")
    clean = clean.drop(columns=["_parsed_date", "is_hazardous_raw"])
    for column in ORBITAL_INPUT_COLUMNS:
        if column in clean.columns:
            clean[column] = pd.to_numeric(clean[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
    clean = clean.sort_values(["close_approach_date", "neo_reference_id"]).reset_index(drop=True)

    rejection_counts = reasons.loc[invalid_mask].value_counts().to_dict()
    report = {
        "input_rows": int(len(df)),
        "valid_rows": int(len(clean)),
        "rejected_rows": int(invalid_mask.sum()),
        "duplicates_removed": int(duplicates_removed),
        "rejections_by_reason": {str(key): int(value) for key, value in rejection_counts.items()},
    }
    rejected = rejected_frame
    return clean, rejected, report


def build_eda_summary(clean: pd.DataFrame, features: pd.DataFrame) -> dict[str, Any]:
    """Compute quantitative EDA facts for the cleaned dataset."""
    target = clean["is_hazardous"].astype(int)
    per_asteroid = target.groupby(clean["neo_reference_id"]).max()
    counts_per_asteroid = clean["neo_reference_id"].value_counts()
    n_rows = int(len(clean))
    n_pos = int(target.sum())
    n_neg = n_rows - n_pos
    stats = {}
    for column in features.columns:
        series = features[column].astype(float)
        stats[column] = {
            "min": float(series.min()),
            "median": float(series.median()),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "std": float(series.std()),
            "skew": float(series.skew()),
            "missing": int(series.isna().sum()),
        }
    return {
        "rows": n_rows,
        "unique_asteroids": int(clean["neo_reference_id"].nunique()),
        "pha_rows": n_pos,
        "benign_rows": n_neg,
        "pha_asteroids": int(per_asteroid.sum()),
        "imbalance_ratio_rows": round(n_neg / n_pos, 3) if n_pos else None,
        "positive_rate_rows": round(n_pos / n_rows, 6) if n_rows else None,
        "positive_rate_asteroids": round(float(per_asteroid.mean()), 6) if len(per_asteroid) else None,
        "repeat_asteroid_fraction": round(float((counts_per_asteroid >= 2).mean()), 4) if n_rows else None,
        "rows_from_repeat_asteroids_fraction": round(
            float(counts_per_asteroid[counts_per_asteroid >= 2].sum() / n_rows), 4
        )
        if n_rows
        else None,
        "date_min": str(clean["close_approach_date"].min()),
        "date_max": str(clean["close_approach_date"].max()),
        "data_source": sorted(clean["data_source"].dropna().astype(str).unique().tolist())
        if "data_source" in clean.columns
        else [],
        "raw_missing_counts": {
            column: int(pd.to_numeric(clean[column], errors="coerce").isna().sum())
            for column in RAW_NUMERIC_COLUMNS
        },
        "feature_stats": stats,
    }


def prepare_dataset(
    source: str | None,
    cfg: dict[str, Any],
    *,
    log: Any = None,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Validate the flat table, add features and write the processed dataset + EDA."""
    log = log or get_logger("features")
    paths = ensure_project_dirs(cfg)
    source = source or cfg["dataset"]["source"]
    flat_paths = {"neows": paths["neows_flat_table"], "jpl_cad": paths["jpl_flat_table"]}
    if source not in flat_paths:
        raise ValueError(f"Unknown source '{source}'. Expected one of {sorted(flat_paths)}")
    flat_path = flat_paths[source]
    if not flat_path.exists():
        raise FileNotFoundError(f"Flat table not found: {flat_path}. Run `python -m src.ingest_neows {source}` first.")

    raw = pd.read_parquet(flat_path)
    clean, rejected, validation_report = validate_close_approach_frame(raw, cfg.get("validation"))
    if clean.empty:
        raise ValueError("No valid rows left after schema validation")

    min_rows = int(cfg["validation"].get("min_rows", 0))
    min_asteroids = int(cfg["validation"].get("min_unique_asteroids", 0))
    unique_asteroids = int(clean["neo_reference_id"].nunique())
    if len(clean) < min_rows or unique_asteroids < min_asteroids:
        raise ValueError(
            f"Dataset too small after validation: rows={len(clean)} (min {min_rows}), "
            f"asteroids={unique_asteroids} (min {min_asteroids})"
        )

    features = build_physical_features(clean, cfg.get("physics"))
    # Keep raw telemetry columns and append only the newly engineered ones.
    new_feature_columns = [column for column in features.columns if column not in clean.columns]
    dataset = pd.concat(
        [clean.reset_index(drop=True), features[new_feature_columns].reset_index(drop=True)], axis=1
    )
    dataset["data_source"] = source

    eda = build_eda_summary(clean, features)
    eda["source"] = source
    eda["validation"] = validation_report

    out_path = paths["processed_dataset"]
    dataset.to_parquet(out_path, index=False)
    write_json(paths["reports_dir"] / "eda_summary.json", eda)
    if not rejected.empty:
        rejected.to_csv(paths["reports_dir"] / "rejected_records.csv", index=False)

    log.info(
        "Processed dataset saved: %s | rows=%d asteroids=%d PHA rows=%d (rate=%.2f%%, IR=%.2f) | rejected=%d dup_removed=%d",
        out_path,
        eda["rows"],
        eda["unique_asteroids"],
        eda["pha_rows"],
        100.0 * (eda["positive_rate_rows"] or 0.0),
        eda["imbalance_ratio_rows"] or float("nan"),
        validation_report["rejected_rows"],
        validation_report["duplicates_removed"],
    )
    return dataset, validation_report, eda


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.features", description="Validate flat table and engineer features")
    parser.add_argument("--config", default=None)
    parser.add_argument("--source", choices=["neows", "jpl_cad"], default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    dataset, report, eda = prepare_dataset(args.source, cfg)
    print(json.dumps({"validation": report, "rows": eda["rows"], "unique_asteroids": eda["unique_asteroids"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
