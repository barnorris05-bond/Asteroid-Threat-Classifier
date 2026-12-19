"""Shared helpers: seeding, logging, config loading and path handling."""

from __future__ import annotations

import json
import logging
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
DEMO_KEY = "DEMO_KEY"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the central YAML configuration."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with cfg_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config file {cfg_path} did not parse to a mapping")
    return cfg


def resolve_path(path_like: str | Path) -> Path:
    """Resolve a path from the config against the project root."""
    path = Path(path_like)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def config_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    """Return every entry under `paths` as an absolute Path."""
    return {key: resolve_path(value) for key, value in cfg["paths"].items()}


def ensure_project_dirs(cfg: dict[str, Any]) -> dict[str, Path]:
    """Create all directories declared in `paths` and return them."""
    paths = config_paths(cfg)
    for path in paths.values():
        if path.suffix:
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path.mkdir(parents=True, exist_ok=True)
    return paths


def set_seed(seed: int) -> None:
    """Seed Python and NumPy. Estimators receive `random_state=seed` explicitly."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def get_logger(name: str = "asteroid") -> logging.Logger:
    """Return a console logger without duplicate handlers."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def read_json(path: str | Path, default: Any = None) -> Any:
    """Read a JSON document. Return `default` when the file is missing."""
    file_path = Path(path)
    if not file_path.exists():
        return default
    with file_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: Any, indent: int = 2) -> Path:
    """Write a JSON document, creating parent folders as needed."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=indent, ensure_ascii=False, default=_json_default)
        handle.write("\n")
    return file_path


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_dotenv_if_present() -> None:
    """Load `.env` from the project root when python-dotenv is installed."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - dependency is in requirements.txt
        return
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)


def get_nasa_api_key(logger: logging.Logger | None = None) -> tuple[str, bool]:
    """Return `(api_key, using_demo_key)` from the environment, falling back to DEMO_KEY."""
    load_dotenv_if_present()
    key = (os.environ.get("NASA_API_KEY") or "").strip()
    if key and key != DEMO_KEY:
        return key, False
    (logger or get_logger("ingest")).warning(
        "NASA_API_KEY is not set. Falling back to DEMO_KEY: NeoWs is rate limited to "
        "10 requests/hour. Add a free key from https://api.nasa.gov/ to .env for bulk pulls."
    )
    return DEMO_KEY, True
