"""NASA near-Earth object ingestion with local caching and retry.

Two real NASA sources are supported and flattened to one shared schema:

* ``neows``    NASA NeoWs ``/feed`` (7-day windows) and ``/neo/browse`` pages.
               Responses are cached verbatim under ``data/raw/neows/``.
* ``jpl_cad``  NASA/JPL CNEOS close-approach data (CAD API) joined with the
               Small-Body Database (SBDB) for the PHA label. Responses are cached
               under ``data/raw/jpl/``. No API key is needed.

Run as a module::

    python -m src.ingest_neows neows --mode browse --pages 5
    python -m src.ingest_neows neows --mode feed --start 2026-11-01 --end 2026-11-30
    python -m src.ingest_neows jpl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
import requests

from src.utils import (
    DEMO_KEY,
    config_paths,
    ensure_project_dirs,
    get_logger,
    get_nasa_api_key,
    load_config,
    write_json,
)

RETRYABLE_STATUS = {429, 500, 502, 503, 504}

FLAT_COLUMNS = [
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
    "data_source",
    "moid_au",
    "eccentricity",
    "perihelion_au",
    "inclination_deg",
]

NUMERIC_FLAT_COLUMNS = [
    "absolute_magnitude_h",
    "diam_min_km",
    "diam_max_km",
    "rel_velocity_kps",
    "miss_distance_au",
    "miss_distance_lunar",
    "miss_distance_km",
    "moid_au",
    "eccentricity",
    "perihelion_au",
    "inclination_deg",
]


class IngestionError(RuntimeError):
    """Base error for ingestion failures."""


class NonRetryableHTTPError(IngestionError):
    """The server answered with a status that a retry cannot fix."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class RetryExhaustedError(IngestionError):
    """All retry attempts failed (rate limit, 5xx or network errors)."""


def _to_float(value: Any) -> float | None:
    """Convert to a finite float, or return None."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def http_get_json(
    url: str,
    params: dict[str, Any] | None = None,
    *,
    cache_path: Path | None = None,
    timeout: float = 30.0,
    max_retries: int = 5,
    backoff_base: float = 4.0,
    max_backoff: float = 120.0,
    session: Any = None,
    sleep: Callable[[float], None] = time.sleep,
    logger: Any = None,
) -> dict[str, Any]:
    """GET a JSON document, cache it on disk, and retry 429/5xx with backoff.

    A cached file that parses as JSON is returned without any network call.
    A corrupted cache file is ignored and fetched again.
    """
    log = logger or get_logger("ingest")
    cache = Path(cache_path) if cache_path is not None else None
    if cache is not None and cache.exists():
        try:
            with cache.open("r", encoding="utf-8") as handle:
                return json.load(handle)
        except (json.JSONDecodeError, OSError):
            log.warning("Ignoring corrupted cache file %s and fetching again", cache)

    client = session if session is not None else requests.Session()
    last_error = "no attempt made"
    for attempt in range(1, max_retries + 1):
        response = None
        try:
            response = client.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:  # network error: retry
            last_error = f"{type(exc).__name__}: {exc}"

        if response is not None:
            status = int(response.status_code)
            if status == 200:
                try:
                    payload = response.json()
                except ValueError as exc:
                    raise IngestionError(f"Response from {url} is not valid JSON") from exc
                if cache is not None:
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    tmp = cache.with_suffix(cache.suffix + ".tmp")
                    with tmp.open("w", encoding="utf-8") as handle:
                        json.dump(payload, handle)
                    tmp.replace(cache)
                return payload
            if status not in RETRYABLE_STATUS:
                body = (getattr(response, "text", "") or "")[:300]
                raise NonRetryableHTTPError(status, f"HTTP {status} from {url}: {body}")
            body = (getattr(response, "text", "") or "")[:200]
            last_error = f"HTTP {status}: {body}"
            if status == 429:
                log.warning("Rate limited (HTTP 429) by %s (attempt %d/%d)", url, attempt, max_retries)

        if attempt == max_retries:
            break

        wait = backoff_base * (2 ** (attempt - 1))
        headers = getattr(response, "headers", None) or {}
        retry_after = headers.get("Retry-After") if hasattr(headers, "get") else None
        if retry_after is not None:
            try:
                wait = float(retry_after)
            except (TypeError, ValueError):
                pass
        wait = max(0.0, min(float(max_backoff), float(wait)))
        log.info("Retrying in %.1fs (%s)", wait, last_error)
        sleep(wait)

    raise RetryExhaustedError(f"Failed after {max_retries} attempts: {last_error}")


@dataclass
class NasaNeoWsClient:
    """Paginated, cached, rate-limit-aware NASA NeoWs client."""

    cache_dir: Path
    api_key: str | None = None
    base_url: str = "https://api.nasa.gov/neo/rest/v1"
    timeout: float = 30.0
    max_retries: int = 5
    backoff_base: float = 4.0
    max_backoff: float = 120.0
    session: Any = None
    sleep: Callable[[float], None] = time.sleep
    logger: Any = None
    using_demo_key: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.cache_dir = Path(self.cache_dir)
        if self.logger is None:
            self.logger = get_logger("ingest")
        if self.api_key is None:
            self.api_key, self.using_demo_key = get_nasa_api_key(self.logger)
        elif self.api_key == DEMO_KEY:
            self.using_demo_key = True
            self.logger.warning("Using DEMO_KEY: NeoWs is rate limited to 10 requests/hour.")

    def _get(self, endpoint: str, params: dict[str, Any], cache_name: str) -> dict[str, Any]:
        query = dict(params)
        query["api_key"] = self.api_key
        url = self.base_url.rstrip("/") + "/" + endpoint.lstrip("/")
        return http_get_json(
            url,
            query,
            cache_path=self.cache_dir / cache_name,
            timeout=self.timeout,
            max_retries=self.max_retries,
            backoff_base=self.backoff_base,
            max_backoff=self.max_backoff,
            session=self.session,
            sleep=self.sleep,
            logger=self.logger,
        )

    def fetch_feed_window(self, start: date, end: date) -> dict[str, Any]:
        """Fetch one NeoWs feed window (maximum 7 days, inclusive)."""
        if end < start:
            raise ValueError("end date must not be before start date")
        if (end - start).days > 6:
            raise ValueError("NeoWs feed windows can span at most 7 days (end - start <= 6)")
        cache_name = f"feed/feed_{start.isoformat()}_{end.isoformat()}.json"
        return self._get("/feed", {"start_date": start.isoformat(), "end_date": end.isoformat()}, cache_name)

    def fetch_feed(self, start: date, end: date, max_windows: int | None = None) -> list[dict[str, Any]]:
        """Fetch consecutive 7-day feed windows between `start` and `end`."""
        payloads: list[dict[str, Any]] = []
        current = start
        while current <= end:
            if max_windows is not None and len(payloads) >= max_windows:
                break
            chunk_end = min(current + timedelta(days=6), end)
            payloads.append(self.fetch_feed_window(current, chunk_end))
            current = chunk_end + timedelta(days=1)
        return payloads

    def fetch_browse_page(self, page: int = 0, size: int = 20) -> dict[str, Any]:
        """Fetch one NeoWs browse page (20 objects per page)."""
        if page < 0:
            raise ValueError("page must be >= 0")
        if not 1 <= size <= 20:
            raise ValueError("NeoWs browse size must be between 1 and 20")
        cache_name = f"browse/browse_page_{page:04d}_size_{size:02d}.json"
        return self._get("/neo/browse", {"page": page, "size": size}, cache_name)

    def fetch_browse(self, pages: int, start_page: int = 0, size: int = 20) -> list[dict[str, Any]]:
        """Fetch `pages` consecutive browse pages."""
        if pages < 0:
            raise ValueError("pages must be >= 0")
        return [self.fetch_browse_page(page, size) for page in range(start_page, start_page + pages)]


def _row_from_neo(neo: dict[str, Any], approach: dict[str, Any], approach_date: str | None = None) -> dict[str, Any] | None:
    """Flatten one NeoWs close-approach record. Return None when a field is unusable."""
    if str(approach.get("orbiting_body", "")).strip().lower() != "earth":
        return None
    reference_id = neo.get("neo_reference_id")
    if reference_id is None or str(reference_id).strip() == "":
        return None
    close_date = approach.get("close_approach_date") or approach_date
    if not close_date:
        return None

    magnitude = _to_float(neo.get("absolute_magnitude_h"))
    diameters = (neo.get("estimated_diameter") or {}).get("kilometers") or {}
    diam_min = _to_float(diameters.get("estimated_diameter_min"))
    diam_max = _to_float(diameters.get("estimated_diameter_max"))
    velocity = _to_float((approach.get("relative_velocity") or {}).get("kilometers_per_second"))
    miss = approach.get("miss_distance") or {}
    miss_au = _to_float(miss.get("astronomical"))
    miss_lunar = _to_float(miss.get("lunar"))
    miss_km = _to_float(miss.get("kilometers"))
    if None in (magnitude, diam_min, diam_max, velocity, miss_au, miss_lunar, miss_km):
        return None

    return {
        "neo_reference_id": str(reference_id).strip(),
        "name": str(neo.get("name") or reference_id).strip(),
        "close_approach_date": str(close_date),
        "absolute_magnitude_h": magnitude,
        "diam_min_km": diam_min,
        "diam_max_km": diam_max,
        "rel_velocity_kps": velocity,
        "miss_distance_au": miss_au,
        "miss_distance_lunar": miss_lunar,
        "miss_distance_km": miss_km,
        "orbiting_body": "Earth",
        "is_hazardous": int(bool(neo.get("is_potentially_hazardous_asteroid", False))),
        "data_source": "neows",
    }


def flatten_feed_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten one NeoWs /feed payload into close-approach rows (Earth only)."""
    rows: list[dict[str, Any]] = []
    by_date = payload.get("near_earth_objects") if isinstance(payload, dict) else None
    if not isinstance(by_date, dict):
        return rows
    for approach_date, neos in by_date.items():
        if not isinstance(neos, list):
            continue
        for neo in neos:
            if not isinstance(neo, dict):
                continue
            approaches = neo.get("close_approach_data") or []
            for approach in approaches:
                if not isinstance(approach, dict):
                    continue
                row = _row_from_neo(neo, approach, approach_date=approach_date)
                if row is not None:
                    rows.append(row)
    return rows


def flatten_browse_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten one NeoWs /neo/browse payload into close-approach rows (Earth only)."""
    rows: list[dict[str, Any]] = []
    neos = payload.get("near_earth_objects") if isinstance(payload, dict) else None
    if isinstance(neos, dict):  # tolerate schema drift
        neos = [item for value in neos.values() for item in (value if isinstance(value, list) else [value])]
    if not isinstance(neos, list):
        return rows
    for neo in neos:
        if not isinstance(neo, dict):
            continue
        approaches = neo.get("close_approach_data") or []
        for approach in approaches:
            if not isinstance(approach, dict):
                continue
            row = _row_from_neo(neo, approach)
            if row is not None:
                rows.append(row)
    return rows


def rows_to_flat_table(rows: Sequence[dict[str, Any]], source: str) -> pd.DataFrame:
    """Build the flat close-approach table: typed, sorted and deduplicated."""
    if not rows:
        return pd.DataFrame({column: pd.Series(dtype="object") for column in FLAT_COLUMNS})
    frame = pd.DataFrame(list(rows))
    for column in FLAT_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    frame = frame[FLAT_COLUMNS].copy()
    frame["neo_reference_id"] = frame["neo_reference_id"].astype(str)
    frame["name"] = frame["name"].astype(str)
    frame["close_approach_date"] = frame["close_approach_date"].astype(str)
    frame["orbiting_body"] = frame["orbiting_body"].astype(str)
    frame["data_source"] = source
    for column in NUMERIC_FLAT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["is_hazardous"] = pd.to_numeric(frame["is_hazardous"], errors="coerce").astype("Int64")
    frame = frame.drop_duplicates(subset=["neo_reference_id", "close_approach_date"], keep="first")
    frame = frame.sort_values(["close_approach_date", "neo_reference_id"]).reset_index(drop=True)
    return frame


# --------------------------------------------------------------------------------------
# NASA/JPL CNEOS bulk source: close-approach data (CAD) + Small-Body Database (SBDB)
# --------------------------------------------------------------------------------------


def fetch_jpl_cad(
    cache_dir: Path,
    *,
    date_min: str = "2000-01-01",
    date_max: str = "2026-12-31",
    dist_max_au: float = 0.3,
    cad_url: str = "https://ssd-api.jpl.nasa.gov/cad.api",
    timeout: float = 120.0,
    max_retries: int = 5,
    backoff_base: float = 3.0,
    max_backoff: float = 60.0,
    session: Any = None,
    sleep: Callable[[float], None] = time.sleep,
    logger: Any = None,
) -> dict[str, Any]:
    """Fetch Earth close approaches from the JPL CAD API (cached)."""
    params = {
        "dist-max": str(dist_max_au),
        "date-min": date_min,
        "date-max": date_max,
        "fullname": "true",
        "diameter": "true",
    }
    cache_path = Path(cache_dir) / f"cad_{date_min}_{date_max}_{dist_max_au}.json"
    return http_get_json(
        cad_url,
        params,
        cache_path=cache_path,
        timeout=timeout,
        max_retries=max_retries,
        backoff_base=backoff_base,
        max_backoff=max_backoff,
        session=session,
        sleep=sleep,
        logger=logger,
    )


def fetch_jpl_sbdb(
    cache_dir: Path,
    *,
    fields: str = "pdes,full_name,H,diameter,pha,class,moid,e,q,i",
    sbdb_url: str = "https://ssd-api.jpl.nasa.gov/sbdb_query.api",
    timeout: float = 120.0,
    max_retries: int = 5,
    backoff_base: float = 3.0,
    max_backoff: float = 60.0,
    session: Any = None,
    sleep: Callable[[float], None] = time.sleep,
    logger: Any = None,
) -> dict[str, Any]:
    """Fetch the NEO table (with PHA flag) from the JPL SBDB query API (cached)."""
    params = {"fields": fields, "sb-kind": "a", "sb-group": "neo"}
    cache_path = Path(cache_dir) / "sbdb_neo.json"
    return http_get_json(
        sbdb_url,
        params,
        cache_path=cache_path,
        timeout=timeout,
        max_retries=max_retries,
        backoff_base=backoff_base,
        max_backoff=max_backoff,
        session=session,
        sleep=sleep,
        logger=logger,
    )


def parse_cad_date(close_date: str) -> str | None:
    """Convert a CAD date like ``2000-Jan-01 02:48`` to ``2000-01-01``."""
    if not isinstance(close_date, str):
        return None
    try:
        return datetime.strptime(close_date.strip()[:11], "%Y-%b-%d").date().isoformat()
    except ValueError:
        return None


def estimate_diameter_range_km(
    absolute_magnitude_h: Any,
    albedo_min: float = 0.05,
    albedo_max: float = 0.25,
    constant_km: float = 1329.0,
) -> tuple[np.ndarray, np.ndarray]:
    """CNEOS diameter estimate D = 1329 / sqrt(p_v) * 10^(-0.2 H) for an albedo range."""
    magnitude = np.asarray(absolute_magnitude_h, dtype=float)
    scale = 10.0 ** (-0.2 * magnitude)
    diam_min = constant_km / math.sqrt(albedo_max) * scale
    diam_max = constant_km / math.sqrt(albedo_min) * scale
    return diam_min, diam_max


def build_jpl_flat_table(
    cad_payload: dict[str, Any],
    sbdb_payload: dict[str, Any],
    physics: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Join CAD close approaches with SBDB PHA labels into the shared flat schema."""
    ph = physics or {}
    au_km = float(ph.get("au_km", 149597870.7))
    lunar_km = float(ph.get("lunar_distance_km", 384400.0))
    albedo_min = float(ph.get("albedo_min", 0.05))
    albedo_max = float(ph.get("albedo_max", 0.25))
    constant_km = float(ph.get("diameter_constant_km", 1329.0))

    sbdb_fields = list(sbdb_payload.get("fields") or [])
    sbdb_by_designation: dict[str, dict[str, Any]] = {}
    for record in sbdb_payload.get("data") or []:
        item = dict(zip(sbdb_fields, record))
        designation = str(item.get("pdes") or "").strip()
        if designation:
            sbdb_by_designation[designation] = item

    cad_fields = list(cad_payload.get("fields") or [])
    rows: list[dict[str, Any]] = []
    stats = {"cad_rows": 0, "unmatched_designation": 0, "missing_fields": 0, "invalid_date": 0, "rows_built": 0}
    for record in cad_payload.get("data") or []:
        stats["cad_rows"] += 1
        item = dict(zip(cad_fields, record))
        designation = str(item.get("des") or "").strip()
        sbdb_item = sbdb_by_designation.get(designation)
        if sbdb_item is None:
            stats["unmatched_designation"] += 1
            continue
        magnitude = _to_float(item.get("h"))
        velocity = _to_float(item.get("v_rel"))
        distance_au = _to_float(item.get("dist"))
        if magnitude is None or velocity is None or distance_au is None:
            stats["missing_fields"] += 1
            continue
        close_date = parse_cad_date(item.get("cd"))
        if close_date is None:
            stats["invalid_date"] += 1
            continue
        pha_flag = str(sbdb_item.get("pha") or "").strip().upper()
        if pha_flag not in {"Y", "N"}:
            stats["missing_fields"] += 1
            continue
        diam_min, diam_max = estimate_diameter_range_km(magnitude, albedo_min, albedo_max, constant_km)
        miss_km = distance_au * au_km
        rows.append(
            {
                "neo_reference_id": designation,
                "name": str(item.get("fullname") or designation).strip(),
                "close_approach_date": close_date,
                "absolute_magnitude_h": magnitude,
                "diam_min_km": float(diam_min),
                "diam_max_km": float(diam_max),
                "rel_velocity_kps": velocity,
                "miss_distance_au": distance_au,
                "miss_distance_lunar": miss_km / lunar_km,
                "miss_distance_km": miss_km,
                "orbiting_body": "Earth",
                "is_hazardous": 1 if pha_flag == "Y" else 0,
                "data_source": "jpl_cad",
                # JPL SBDB orbital elements (all fields present in the cached NEO table).
                "moid_au": _to_float(sbdb_item.get("moid")),
                "eccentricity": _to_float(sbdb_item.get("e")),
                "perihelion_au": _to_float(sbdb_item.get("q")),
                "inclination_deg": _to_float(sbdb_item.get("i")),
            }
        )
        stats["rows_built"] += 1

    table = rows_to_flat_table(rows, source="jpl_cad")
    return table, stats


def describe_flat_table(table: pd.DataFrame) -> dict[str, Any]:
    """Summarize a flat table, including class imbalance."""
    if table.empty:
        return {"rows": 0, "unique_asteroids": 0, "pha_rows": 0, "pha_asteroids": 0}
    target = pd.to_numeric(table["is_hazardous"], errors="coerce").fillna(0).astype(int)
    per_asteroid = target.groupby(table["neo_reference_id"]).max()
    rows = int(len(table))
    pha_rows = int(target.sum())
    negatives = rows - pha_rows
    return {
        "rows": rows,
        "unique_asteroids": int(table["neo_reference_id"].nunique()),
        "pha_rows": pha_rows,
        "pha_asteroids": int(per_asteroid.sum()),
        "positive_rate_rows": round(pha_rows / rows, 6) if rows else 0.0,
        "imbalance_ratio_rows": round(negatives / pha_rows, 3) if pha_rows else float("inf"),
        "date_min": str(table["close_approach_date"].min()),
        "date_max": str(table["close_approach_date"].max()),
        "repeat_visitor_fraction": round(float((table["neo_reference_id"].value_counts() >= 2).mean()), 4),
        "data_source": str(table["data_source"].iloc[0]) if "data_source" in table.columns else None,
    }


def _run_neows(args: argparse.Namespace, cfg: dict[str, Any], log: Any) -> int:
    paths = ensure_project_dirs(cfg)
    neows_cfg = cfg["dataset"]["neows"]
    client = NasaNeoWsClient(
        cache_dir=paths["neows_cache_dir"],
        base_url=neows_cfg["base_url"],
        timeout=float(neows_cfg["timeout_seconds"]),
        max_retries=int(neows_cfg["max_retries"]),
        backoff_base=float(neows_cfg["backoff_base_seconds"]),
        max_backoff=float(neows_cfg["max_backoff_seconds"]),
        logger=log,
    )
    mode = args.mode or neows_cfg["mode"]
    try:
        if mode == "browse":
            pages = int(args.pages if args.pages is not None else neows_cfg["browse_pages"])
            size = int(args.size if args.size is not None else neows_cfg["browse_page_size"])
            payloads = client.fetch_browse(pages=pages, start_page=int(args.start_page), size=size)
            rows = [row for payload in payloads for row in flatten_browse_payload(payload)]
        else:
            start = date.fromisoformat(args.start or neows_cfg["feed_start"])
            end = date.fromisoformat(args.end or neows_cfg["feed_end"])
            payloads = client.fetch_feed(start=start, end=end, max_windows=args.max_windows)
            rows = [row for payload in payloads for row in flatten_feed_payload(payload)]
    except (IngestionError, ValueError) as exc:
        log.error("NeoWs ingestion stopped: %s", exc)
        log.error("Hint: DEMO_KEY allows only 10 NeoWs requests per hour. Set NASA_API_KEY in .env, then run again; cached windows are reused.")
        return 2

    table = rows_to_flat_table(rows, source="neows")
    out_path = paths["neows_flat_table"]
    table.to_parquet(out_path, index=False)
    summary = describe_flat_table(table)
    summary["payloads_processed"] = len(payloads)
    summary["mode"] = mode
    summary["using_demo_key"] = client.using_demo_key
    write_json(paths["reports_dir"] / "neows_ingestion_summary.json", summary)
    log.info("NeoWs flat table saved to %s", out_path)
    log.info("NeoWs summary: %s", json.dumps(summary))
    return 0


def _run_jpl(args: argparse.Namespace, cfg: dict[str, Any], log: Any) -> int:
    paths = ensure_project_dirs(cfg)
    jpl_cfg = cfg["dataset"]["jpl_cad"]
    try:
        cad_payload = fetch_jpl_cad(
            paths["jpl_cache_dir"],
            date_min=args.date_min or jpl_cfg["date_min"],
            date_max=args.date_max or jpl_cfg["date_max"],
            dist_max_au=float(args.dist_max if args.dist_max is not None else jpl_cfg["dist_max_au"]),
            cad_url=jpl_cfg["cad_url"],
            timeout=float(jpl_cfg["timeout_seconds"]),
            max_retries=int(jpl_cfg["max_retries"]),
            backoff_base=float(jpl_cfg["backoff_base_seconds"]),
            max_backoff=float(jpl_cfg["max_backoff_seconds"]),
            logger=log,
        )
        sbdb_payload = fetch_jpl_sbdb(
            paths["jpl_cache_dir"],
            fields=jpl_cfg["sbdb_fields"],
            sbdb_url=jpl_cfg["sbdb_url"],
            timeout=float(jpl_cfg["timeout_seconds"]),
            max_retries=int(jpl_cfg["max_retries"]),
            backoff_base=float(jpl_cfg["backoff_base_seconds"]),
            max_backoff=float(jpl_cfg["max_backoff_seconds"]),
            logger=log,
        )
    except IngestionError as exc:
        log.error("JPL ingestion failed: %s", exc)
        return 2

    table, stats = build_jpl_flat_table(cad_payload, sbdb_payload, physics=cfg["physics"])
    out_path = paths["jpl_flat_table"]
    table.to_parquet(out_path, index=False)
    summary = describe_flat_table(table)
    summary.update(stats)
    write_json(paths["reports_dir"] / "jpl_ingestion_summary.json", summary)
    log.info("JPL flat table saved to %s", out_path)
    log.info("JPL summary: %s", json.dumps(summary))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.ingest_neows", description="NASA NEO ingestion with caching")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    neows = sub.add_parser("neows", help="Ingest NASA NeoWs feed or browse payloads")
    neows.add_argument("--mode", choices=["browse", "feed"], default=None)
    neows.add_argument("--pages", type=int, default=None, help="Browse: number of pages (20 objects per page)")
    neows.add_argument("--start-page", type=int, default=0)
    neows.add_argument("--size", type=int, default=None, help="Browse page size (1-20)")
    neows.add_argument("--start", default=None, help="Feed: start date YYYY-MM-DD")
    neows.add_argument("--end", default=None, help="Feed: end date YYYY-MM-DD")
    neows.add_argument("--max-windows", type=int, default=None, help="Feed: maximum 7-day windows to fetch")

    jpl = sub.add_parser("jpl", help="Ingest NASA/JPL CNEOS CAD + SBDB bulk data")
    jpl.add_argument("--date-min", default=None)
    jpl.add_argument("--date-max", default=None)
    jpl.add_argument("--dist-max", type=float, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    log = get_logger("ingest")
    if args.command == "neows":
        return _run_neows(args, cfg, log)
    return _run_jpl(args, cfg, log)


if __name__ == "__main__":
    sys.exit(main())
