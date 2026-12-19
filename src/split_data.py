"""Leak-free grouped, class-stratified train/validation/test splitting.

Every unique ``neo_reference_id`` is placed in exactly one split, so repeated
close approaches of the same asteroid can never cross split boundaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.utils import config_paths, ensure_project_dirs, get_logger, load_config, read_json, write_json


def _ids_digest(ids: Sequence[str]) -> str:
    payload = "\n".join(sorted(str(item) for item in ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def make_grouped_stratified_splits(
    df: pd.DataFrame,
    *,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
    group_column: str = "neo_reference_id",
    target_column: str = "is_hazardous",
) -> dict[str, list[str]]:
    """Return group IDs for train/val/test with per-class stratified allocation.

    Groups of each class are shuffled with ``numpy.random.default_rng(seed)`` and
    assigned to test, then validation, until the target row share is reached.
    At least one group per class is kept for train, validation and test when
    that many groups exist.
    """
    if not (0.0 < val_size < 1.0) or not (0.0 < test_size < 1.0) or val_size + test_size >= 1.0:
        raise ValueError("val_size and test_size must be in (0, 1) and sum to less than 1")

    table = df[[group_column, target_column]].copy()
    table[group_column] = table[group_column].astype(str)
    if table[target_column].isna().any():
        raise ValueError("Target column contains missing values")
    if (table.groupby(group_column)[target_column].nunique() > 1).any():
        raise ValueError("Target is not constant inside at least one group; cannot stratify by group label")

    rng = np.random.default_rng(seed)
    group_table = (
        table.groupby(group_column, as_index=False)[target_column]
        .agg(label="max", size="size")
        .sort_values(group_column)
        .reset_index(drop=True)
    )

    test_ids: list[str] = []
    val_ids: list[str] = []
    all_ids: list[str] = []

    for label in sorted(group_table["label"].unique()):
        block = group_table[group_table["label"] == label].reset_index(drop=True)
        order = rng.permutation(len(block))
        items = [(str(block.at[i, group_column]), int(block.at[i, "size"])) for i in order]
        all_ids.extend(item[0] for item in items)
        n = len(items)
        if n == 0:
            continue
        if n < 3:
            # Not enough groups to populate three splits: keep the class in train.
            continue

        total_rows = sum(size for _, size in items)
        test_target = test_size * total_rows
        val_target = val_size * total_rows

        index = 0
        accumulated = 0
        while index < n - 2 and accumulated < test_target:
            test_ids.append(items[index][0])
            accumulated += items[index][1]
            index += 1
        if not any(item_id in test_ids for item_id in (g for g, _ in items)) and index < n - 1:
            test_ids.append(items[index][0])
            index += 1

        accumulated = 0
        while index < n - 1 and accumulated < val_target:
            val_ids.append(items[index][0])
            accumulated += items[index][1]
            index += 1

    test_set, val_set = set(test_ids), set(val_ids)
    splits = {
        "train": sorted(item for item in all_ids if item not in test_set and item not in val_set),
        "val": sorted(val_set),
        "test": sorted(test_set),
    }
    assert_no_group_overlap(splits)
    return splits


def assert_no_group_overlap(splits: dict[str, list[str]] | dict[str, set[str]]) -> None:
    """Raise when any group ID appears in more than one split."""
    names = list(splits)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = set(splits[left]) & set(splits[right])
            if overlap:
                sample = sorted(overlap)[:5]
                raise AssertionError(f"Group leakage detected between {left} and {right}: {sample}")
    for name, ids in splits.items():
        if len(ids) == 0:
            raise AssertionError(f"Split '{name}' is empty")


def rows_for_splits(
    df: pd.DataFrame,
    splits: dict[str, list[str]],
    group_column: str = "neo_reference_id",
) -> dict[str, np.ndarray]:
    """Map group IDs to positional row indices (sorted ascending)."""
    groups = df[group_column].astype(str)
    row_splits: dict[str, np.ndarray] = {}
    for name, ids in splits.items():
        id_set = set(ids)
        row_splits[name] = np.flatnonzero(groups.isin(id_set).to_numpy())
    covered = np.concatenate(list(row_splits.values()))
    if len(covered) != len(df) or len(np.unique(covered)) != len(df):
        raise AssertionError("Split row indices do not cover every row exactly once")
    return row_splits


def summarize_split(df: pd.DataFrame, row_index: np.ndarray, group_column: str = "neo_reference_id") -> dict[str, Any]:
    """Summary statistics for one split."""
    subset = df.iloc[row_index]
    target = subset["is_hazardous"].astype(int)
    per_asteroid = target.groupby(subset[group_column].astype(str)).max()
    return {
        "rows": int(len(subset)),
        "asteroids": int(subset[group_column].nunique()),
        "pha_rows": int(target.sum()),
        "pha_asteroids": int(per_asteroid.sum()),
        "positive_rate_rows": round(float(target.mean()), 6) if len(subset) else None,
    }


def save_splits(
    df: pd.DataFrame,
    splits: dict[str, list[str]],
    splits_dir: Path,
    *,
    seed: int,
    method: str = "grouped_stratified_holdout",
    group_column: str = "neo_reference_id",
) -> dict[str, Any]:
    """Persist ID lists and a manifest with hashes and summary statistics."""
    splits_dir = Path(splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    assert_no_group_overlap(splits)
    row_splits = rows_for_splits(df, splits, group_column)
    manifest: dict[str, Any] = {
        "method": method,
        "seed": seed,
        "group_column": group_column,
        "n_rows_total": int(len(df)),
        "splits": {},
    }
    for name in ("train", "val", "test"):
        ids = sorted(splits[name])
        write_json(splits_dir / f"{name}_ids.json", {"seed": seed, "group_column": group_column, "ids": ids}, indent=0)
        summary = summarize_split(df, row_splits[name], group_column)
        summary["ids_sha256"] = _ids_digest(ids)
        manifest["splits"][name] = summary
    write_json(splits_dir / "split_manifest.json", manifest)
    return manifest


def load_splits(
    df: pd.DataFrame,
    splits_dir: Path,
    group_column: str = "neo_reference_id",
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load persisted split IDs, verify the manifest and return row indices."""
    splits_dir = Path(splits_dir)
    manifest_path = splits_dir / "split_manifest.json"
    manifest = read_json(manifest_path)
    if manifest is None:
        raise FileNotFoundError(f"Split manifest not found: {manifest_path}. Run `python -m src.split_data` first.")
    splits: dict[str, list[str]] = {}
    for name in ("train", "val", "test"):
        payload = read_json(splits_dir / f"{name}_ids.json")
        if payload is None:
            raise FileNotFoundError(f"Split file missing for '{name}' in {splits_dir}")
        ids = [str(item) for item in payload["ids"]]
        expected_digest = manifest["splits"][name].get("ids_sha256")
        if expected_digest and _ids_digest(ids) != expected_digest:
            raise AssertionError(f"Split '{name}' IDs do not match the manifest digest")
        splits[name] = ids
    assert_no_group_overlap(splits)
    known_groups = set(df[group_column].astype(str))
    for name, ids in splits.items():
        unknown = set(ids) - known_groups
        if unknown:
            raise AssertionError(f"Split '{name}' references {len(unknown)} groups not present in the dataset")
    row_splits = rows_for_splits(df, splits, group_column)
    return row_splits, manifest


def make_cv_splitter(n_splits: int = 5, seed: int = 42) -> StratifiedGroupKFold:
    """Entity-aware, class-stratified K-fold splitter for CV inside the train split."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.split_data", description="Create leak-free grouped splits")
    parser.add_argument("--config", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    paths = ensure_project_dirs(cfg)
    log = get_logger("split")
    dataset_path = paths["processed_dataset"]
    if not dataset_path.exists():
        log.error("Processed dataset not found: %s. Run `python -m src.features` first.", dataset_path)
        return 2
    df = pd.read_parquet(dataset_path)
    split_cfg = cfg["split"]
    splits = make_grouped_stratified_splits(
        df,
        val_size=float(split_cfg["val_size"]),
        test_size=float(split_cfg["test_size"]),
        seed=int(cfg["seed"]),
        group_column=split_cfg["group_column"],
        target_column=split_cfg["target_column"],
    )
    manifest = save_splits(
        df,
        splits,
        paths["splits_dir"],
        seed=int(cfg["seed"]),
        method=split_cfg["method"],
        group_column=split_cfg["group_column"],
    )
    log.info("Split manifest saved to %s", paths["splits_dir"] / "split_manifest.json")
    for name, summary in manifest["splits"].items():
        log.info(
            "%-5s rows=%d asteroids=%d PHA rows=%d (rate=%.2f%%) PHA asteroids=%d",
            name,
            summary["rows"],
            summary["asteroids"],
            summary["pha_rows"],
            100.0 * (summary["positive_rate_rows"] or 0.0),
            summary["pha_asteroids"],
        )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
