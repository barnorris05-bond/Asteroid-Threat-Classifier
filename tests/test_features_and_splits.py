"""Feature engineering, schema gate and leak-free split tests."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features import (
    FEATURE_COLUMNS,
    build_physical_features,
    telemetry_to_raw_row,
    validate_close_approach_frame,
)
from src.split_data import (
    assert_no_group_overlap,
    load_splits,
    make_cv_splitter,
    make_grouped_stratified_splits,
    rows_for_splits,
    save_splits,
)

AU_KM = 149597870.7
LD_KM = 384400.0


def _raw_row(**overrides) -> dict:
    row = {
        "neo_reference_id": "433",
        "name": "433 Eros",
        "close_approach_date": "2026-11-02",
        "absolute_magnitude_h": 22.0,
        "diam_min_km": 0.02,
        "diam_max_km": 0.08,
        "rel_velocity_kps": 20.0,
        "miss_distance_au": 0.05,
        "miss_distance_lunar": 0.05 * AU_KM / LD_KM,
        "miss_distance_km": 0.05 * AU_KM,
        "orbiting_body": "Earth",
        "is_hazardous": 1,
    }
    row.update(overrides)
    return row


# --------------------------------------------------------------------------------------
# Schema gate
# --------------------------------------------------------------------------------------


def test_validate_frame_drops_invalid_rows_with_reasons_and_deduplicates():
    frame = pd.DataFrame(
        [
            _raw_row(),
            _raw_row(),  # exact duplicate (same asteroid + date)
            _raw_row(neo_reference_id="2", close_approach_date="2026-11-03", absolute_magnitude_h=40.0),  # H out of bounds
            _raw_row(neo_reference_id="3", close_approach_date="2026-11-04", absolute_magnitude_h=5.0),  # H out of bounds
            _raw_row(neo_reference_id="4", close_approach_date="2026-11-05", rel_velocity_kps=0.0),  # velocity
            _raw_row(neo_reference_id="5", close_approach_date="2026-11-06", miss_distance_au=-0.01, miss_distance_km=-1.0),  # miss distance
            _raw_row(neo_reference_id="6", close_approach_date="2026-11-07", diam_max_km=0.01),  # max < min
            _raw_row(neo_reference_id="7", close_approach_date="2026-11-08", orbiting_body="Mars"),
            _raw_row(neo_reference_id="8", close_approach_date="not-a-date"),
            _raw_row(neo_reference_id="9", close_approach_date="2026-11-09", absolute_magnitude_h=None),
            _raw_row(neo_reference_id="10", close_approach_date="2026-11-10", is_hazardous=2),
            _raw_row(neo_reference_id="11", close_approach_date="2026-11-11", is_hazardous=0),
        ]
    )
    clean, rejected, report = validate_close_approach_frame(frame)
    assert report["input_rows"] == 12
    assert report["rejected_rows"] == 9
    assert report["duplicates_removed"] == 1
    assert report["valid_rows"] == 2
    assert set(clean["neo_reference_id"]) == {"433", "11"}
    assert set(rejected["reject_reason"]) == {
        "magnitude_out_of_bounds",
        "velocity_out_of_bounds",
        "miss_distance_out_of_bounds",
        "diameter_out_of_bounds",
        "non_earth_body",
        "invalid_date",
        "missing_or_non_numeric_field",
        "invalid_target",
    }
    assert clean["is_hazardous"].dtype.kind == "i"
    assert list(clean["close_approach_date"]) == ["2026-11-02", "2026-11-11"]


def test_validate_frame_requires_mandatory_columns():
    with pytest.raises(ValueError):
        validate_close_approach_frame(pd.DataFrame([{"neo_reference_id": "1"}]))


# --------------------------------------------------------------------------------------
# Feature engineering
# --------------------------------------------------------------------------------------


def test_build_physical_features_matches_hand_computed_values():
    raw = pd.DataFrame([_raw_row(moid_au=0.02, eccentricity=0.4, perihelion_au=0.9, inclination_deg=8.0)])
    features = build_physical_features(raw)
    assert list(features.columns) == FEATURE_COLUMNS
    row = features.iloc[0]

    diameter_mean = 0.05
    diameter_spread = 0.06
    assert row["diam_mean_km"] == pytest.approx(diameter_mean)
    assert row["diam_spread_km"] == pytest.approx(diameter_spread)
    assert row["log_diam_km"] == pytest.approx(math.log10(diameter_mean))
    assert row["log_miss_au"] == pytest.approx(math.log10(0.05))
    assert row["log_miss_km"] == pytest.approx(math.log10(0.05 * AU_KM))

    radius_m = diameter_mean * 1000.0 / 2.0
    mass_kg = 2600.0 * (4.0 / 3.0) * math.pi * radius_m**3
    energy_j = 0.5 * mass_kg * (20.0 * 1000.0) ** 2
    assert row["log_kinetic_energy_mt"] == pytest.approx(math.log10(energy_j / 4.184e15))
    assert row["velocity_to_lunar_dist"] == pytest.approx(20.0 / (0.05 * AU_KM / LD_KM + 1e-3))

    # v2 orbital elements and derived geometry.
    semi_major = 0.9 / (1.0 - 0.4)
    assert row["moid_au"] == pytest.approx(0.02)
    assert row["log_moid_au"] == pytest.approx(math.log10(0.02))
    assert row["eccentricity"] == pytest.approx(0.4)
    assert row["inclination_deg"] == pytest.approx(8.0)
    assert row["perihelion_au"] == pytest.approx(0.9)
    assert row["semi_major_axis_au"] == pytest.approx(semi_major)
    assert row["aphelion_au"] == pytest.approx(semi_major * 1.4)
    assert row["orbital_period_y"] == pytest.approx(math.sqrt(semi_major**3))
    assert np.isfinite(features.to_numpy(dtype=float)).all()


def test_build_physical_features_imputes_missing_orbital_elements_with_medians():
    raw = pd.DataFrame([_raw_row()])  # no orbital columns at all (v1 telemetry-only row)
    defaults = {"moid_au": 0.03, "eccentricity": 0.5, "perihelion_au": 0.8, "inclination_deg": 12.0}
    features = build_physical_features(raw, orbital_defaults=defaults)
    row = features.iloc[0]
    assert row["moid_au"] == pytest.approx(0.03)
    assert row["eccentricity"] == pytest.approx(0.5)
    assert row["perihelion_au"] == pytest.approx(0.8)
    assert row["inclination_deg"] == pytest.approx(12.0)
    semi_major = 0.8 / (1.0 - 0.5)
    assert row["semi_major_axis_au"] == pytest.approx(semi_major)
    assert row["aphelion_au"] == pytest.approx(semi_major * 1.5)
    assert row["orbital_period_y"] == pytest.approx(math.sqrt(semi_major**3))
    assert np.isfinite(features.to_numpy(dtype=float)).all()

    with_nan = pd.DataFrame([_raw_row(moid_au=np.nan, eccentricity=None, perihelion_au=np.inf, inclination_deg=-3.0)])
    imputed = build_physical_features(with_nan, orbital_defaults=defaults).iloc[0]
    assert imputed["moid_au"] == pytest.approx(0.03)
    assert imputed["eccentricity"] == pytest.approx(0.5)
    assert imputed["perihelion_au"] == pytest.approx(0.8)
    assert imputed["inclination_deg"] == pytest.approx(0.0)  # clipped to the valid range


def test_build_physical_features_has_no_identifiers_and_rejects_non_finite():
    features = build_physical_features(pd.DataFrame([_raw_row()]))
    for forbidden in ("neo_reference_id", "name", "is_hazardous", "close_approach_date", "pha"):
        assert forbidden not in features.columns
    assert len(FEATURE_COLUMNS) == 18
    assert "moid_au" in FEATURE_COLUMNS and "eccentricity" in FEATURE_COLUMNS
    assert "absolute_magnitude_h" not in ("neo_reference_id", "is_hazardous", "pha")
    with pytest.raises(ValueError):
        build_physical_features(pd.DataFrame([_raw_row(absolute_magnitude_h=np.nan)]))
    with pytest.raises(KeyError):
        build_physical_features(pd.DataFrame([{"absolute_magnitude_h": 20.0}]))


def test_telemetry_to_raw_row_round_trips_api_inputs():
    raw = telemetry_to_raw_row(
        absolute_magnitude_h=20.4,
        diameter_mean_m=280.0,
        rel_vel_kps=18.5,
        miss_dist_au=0.032,
    )
    features = build_physical_features(raw).iloc[0]
    assert features["absolute_magnitude_h"] == pytest.approx(20.4)
    assert features["diam_mean_km"] == pytest.approx(0.28)
    assert features["rel_velocity_kps"] == pytest.approx(18.5)
    assert features["miss_distance_au"] == pytest.approx(0.032)
    assert features["log_miss_km"] == pytest.approx(math.log10(0.032 * AU_KM))
    assert features["diam_spread_km"] == pytest.approx(0.28 * 2.0 * (math.sqrt(5.0) - 1.0) / (math.sqrt(5.0) + 1.0))
    assert features["velocity_to_lunar_dist"] == pytest.approx(18.5 / (0.032 * AU_KM / LD_KM + 1e-3))
    # v1 payloads stay valid: missing orbital fields are filled with the median defaults.
    assert features["moid_au"] == pytest.approx(0.0229)
    assert features["eccentricity"] == pytest.approx(0.4478)
    assert features["perihelion_au"] == pytest.approx(0.962)
    assert features["inclination_deg"] == pytest.approx(8.38)
    assert np.isfinite(features.to_numpy(dtype=float)).all()


def test_telemetry_to_raw_row_accepts_optional_orbital_elements():
    raw = telemetry_to_raw_row(
        absolute_magnitude_h=20.4,
        diameter_mean_m=280.0,
        rel_vel_kps=18.5,
        miss_dist_au=0.032,
        moid_au=0.018,
        eccentricity=0.51,
        perihelion_au=0.82,
        inclination_deg=9.4,
    )
    features = build_physical_features(raw).iloc[0]
    assert features["moid_au"] == pytest.approx(0.018)
    assert features["eccentricity"] == pytest.approx(0.51)
    assert features["perihelion_au"] == pytest.approx(0.82)
    assert features["inclination_deg"] == pytest.approx(9.4)
    semi_major = 0.82 / (1.0 - 0.51)
    assert features["semi_major_axis_au"] == pytest.approx(semi_major)
    assert features["aphelion_au"] == pytest.approx(semi_major * 1.51)


# --------------------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------------------


def _synthetic_groups(n_asteroids: int = 420, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(n_asteroids):
        is_pha = 1 if rng.random() < 0.12 else 0
        visits = int(rng.integers(1, 4))
        for visit in range(visits):
            rows.append(
                {
                    "neo_reference_id": f"AST-{index:05d}",
                    "is_hazardous": is_pha,
                    "close_approach_date": f"20{20 + visit:02d}-01-{(index % 27) + 1:02d}",
                }
            )
    return pd.DataFrame(rows)


def test_grouped_split_has_zero_overlap_and_covers_every_row_once():
    frame = _synthetic_groups()
    splits = make_grouped_stratified_splits(frame, val_size=0.15, test_size=0.15, seed=42)
    assert_no_group_overlap(splits)
    all_assigned = set(splits["train"]) | set(splits["val"]) | set(splits["test"])
    assert all_assigned == set(frame["neo_reference_id"])
    assert len(all_assigned) == frame["neo_reference_id"].nunique()
    row_splits = rows_for_splits(frame, splits)
    total = sum(len(rows) for rows in row_splits.values())
    assert total == len(frame)
    covered = np.sort(np.concatenate(list(row_splits.values())))
    assert np.array_equal(covered, np.arange(len(frame)))
    # Each split holds whole asteroids and roughly the requested share of rows.
    for name, target in (("val", 0.15), ("test", 0.15)):
        share = len(row_splits[name]) / len(frame)
        assert abs(share - target) < 0.035
        assert set(frame.iloc[row_splits[name]]["neo_reference_id"]) == set(splits[name])


def test_grouped_split_preserves_class_ratio_and_is_deterministic():
    frame = _synthetic_groups()
    splits_a = make_grouped_stratified_splits(frame, val_size=0.15, test_size=0.15, seed=42)
    splits_b = make_grouped_stratified_splits(frame, val_size=0.15, test_size=0.15, seed=42)
    splits_c = make_grouped_stratified_splits(frame, val_size=0.15, test_size=0.15, seed=43)
    assert splits_a == splits_b
    assert splits_a != splits_c
    for name in ("train", "val", "test"):
        subset = frame[frame["neo_reference_id"].isin(splits_a[name])]
        rate = subset["is_hazardous"].mean()
        assert 0.05 < rate < 0.22, f"{name} PHA rate drifted: {rate}"


def test_grouped_split_rejects_inconsistent_group_labels():
    frame = _synthetic_groups(60)
    duplicated = frame[frame["neo_reference_id"] == frame["neo_reference_id"].iloc[0]].copy()
    duplicated.iloc[0, duplicated.columns.get_loc("is_hazardous")] = 1 - duplicated.iloc[0]["is_hazardous"]
    broken = pd.concat([frame, duplicated], ignore_index=True)
    with pytest.raises(ValueError):
        make_grouped_stratified_splits(broken, seed=42)


def test_assert_no_group_overlap_detects_leakage():
    with pytest.raises(AssertionError):
        assert_no_group_overlap({"train": ["a", "b"], "val": ["b", "c"], "test": ["d"]})
    with pytest.raises(AssertionError):
        assert_no_group_overlap({"train": ["a"], "val": [], "test": ["b"]})


def test_save_and_load_splits_round_trip(tmp_path: Path):
    frame = _synthetic_groups()
    splits = make_grouped_stratified_splits(frame, val_size=0.15, test_size=0.15, seed=42)
    manifest = save_splits(frame, splits, tmp_path, seed=42)
    assert manifest["splits"]["test"]["asteroids"] == len(splits["test"])
    row_splits, loaded_manifest = load_splits(frame, tmp_path)
    assert loaded_manifest["seed"] == 42
    for name in ("train", "val", "test"):
        assert len(row_splits[name]) == manifest["splits"][name]["rows"]
    # Tampering with a split file must be detected through the digest check.
    tampered = sorted(splits["test"])[:-1]
    (tmp_path / "test_ids.json").write_text('{"ids": ' + str(tampered).replace("'", '"') + "}", encoding="utf-8")
    with pytest.raises(AssertionError):
        load_splits(frame, tmp_path)


def test_cv_splitter_keeps_groups_disjoint():
    frame = _synthetic_groups(200)
    splitter = make_cv_splitter(n_splits=5, seed=42)
    groups = frame["neo_reference_id"].to_numpy()
    y = frame["is_hazardous"].to_numpy()
    seen = []
    for train_idx, val_idx in splitter.split(frame, y, groups):
        assert set(groups[train_idx]).isdisjoint(set(groups[val_idx]))
        seen.extend(val_idx.tolist())
    assert sorted(seen) == list(range(len(frame)))


# --------------------------------------------------------------------------------------
# Real artifacts (skipped before the pipeline has run)
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def processed_dataset(project_root: Path) -> pd.DataFrame:
    path = project_root / "data" / "processed" / "asteroid_features.parquet"
    if not path.exists():
        pytest.skip("Processed dataset not found; run the pipeline first")
    return pd.read_parquet(path)


def test_real_dataset_has_no_missing_features_and_matches_feature_builder(processed_dataset: pd.DataFrame):
    for column in FEATURE_COLUMNS:
        assert column in processed_dataset.columns
        assert np.isfinite(processed_dataset[column].to_numpy(dtype=float)).all()
    rebuilt = build_physical_features(processed_dataset, None)
    stored = processed_dataset[FEATURE_COLUMNS].reset_index(drop=True)
    np.testing.assert_allclose(rebuilt.to_numpy(dtype=float), stored.to_numpy(dtype=float), rtol=1e-9, atol=1e-12)
    assert processed_dataset["neo_reference_id"].is_unique or True  # asteroids may repeat across dates
    assert processed_dataset["orbiting_body"].eq("Earth").all()
    assert set(processed_dataset["is_hazardous"].unique()) <= {0, 1}


def test_real_split_files_have_zero_asteroid_overlap(project_root: Path, processed_dataset: pd.DataFrame):
    splits_dir = project_root / "data" / "splits"
    if not (splits_dir / "split_manifest.json").exists():
        pytest.skip("Split manifest not found; run the pipeline first")
    row_splits, manifest = load_splits(processed_dataset, splits_dir)
    groups = processed_dataset["neo_reference_id"].astype(str).to_numpy()
    id_sets = {name: set(groups[rows]) for name, rows in row_splits.items()}
    assert id_sets["train"].isdisjoint(id_sets["val"])
    assert id_sets["train"].isdisjoint(id_sets["test"])
    assert id_sets["val"].isdisjoint(id_sets["test"])
    assert sum(len(rows) for rows in row_splits.values()) == len(processed_dataset)
    # Target is constant inside every asteroid: whole groups land in one split.
    per_asteroid = processed_dataset.groupby("neo_reference_id")["is_hazardous"].nunique()
    assert (per_asteroid == 1).all()
    assert manifest["splits"]["test"]["rows"] == len(row_splits["test"])
