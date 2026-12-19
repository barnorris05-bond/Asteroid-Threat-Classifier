"""Ingestion tests: payload flattening, retry/backoff, caching, JPL join, key fallback."""

from __future__ import annotations

import json
import logging
import math
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from src.ingest_neows import (
    NasaNeoWsClient,
    NonRetryableHTTPError,
    RetryExhaustedError,
    build_jpl_flat_table,
    flatten_browse_payload,
    flatten_feed_payload,
    http_get_json,
    rows_to_flat_table,
)
from src.utils import DEMO_KEY, get_nasa_api_key


class FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None, headers: dict | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.headers = headers or {}
        self.text = text or (json.dumps(self._payload) if payload is not None else "")

    def json(self) -> dict:
        return self._payload


class FakeSession:
    """Returns queued responses (or exceptions) and records every call."""

    def __init__(self, responses: list) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": dict(params or {}), "timeout": timeout})
        item = self.responses.pop(0) if self.responses else FakeResponse(500, text="no response queued")
        if isinstance(item, Exception):
            raise item
        return item


class RecordingSleep:
    def __init__(self) -> None:
        self.waits: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.waits.append(float(seconds))


def _neo(reference_id: str = "1001", hazardous: bool = False, **overrides) -> dict:
    neo = {
        "id": reference_id,
        "neo_reference_id": reference_id,
        "name": f"{reference_id} Test Object",
        "absolute_magnitude_h": 21.5,
        "is_potentially_hazardous_asteroid": hazardous,
        "is_sentry_object": False,
        "estimated_diameter": {
            "kilometers": {"estimated_diameter_min": 0.12, "estimated_diameter_max": 0.27},
        },
        "close_approach_data": [
            {
                "close_approach_date": "2026-11-02",
                "close_approach_date_full": "2026-Nov-02 03:10",
                "orbiting_body": "Earth",
                "relative_velocity": {"kilometers_per_second": "12.5", "kilometers_per_hour": "45000"},
                "miss_distance": {"astronomical": "0.0412", "lunar": "16.03", "kilometers": "6163490.5"},
            }
        ],
    }
    neo.update(overrides)
    return neo


def _feed_payload(neos: list[dict], approach_date: str = "2026-11-02") -> dict:
    return {"element_count": len(neos), "near_earth_objects": {approach_date: neos}}


def _browse_payload(neos: list[dict]) -> dict:
    return {"page": {"size": 20, "number": 0}, "near_earth_objects": neos}


def _cad_payload() -> dict:
    return {
        "fields": ["des", "orbit_id", "jd", "cd", "dist", "dist_min", "dist_max", "v_rel", "v_inf", "t_sigma_f", "h", "diameter", "diameter_sigma", "fullname"],
        "data": [
            ["433", "1", "2451544.6", "2000-Jan-01 02:48", "0.1", "0.09", "0.11", "10.5", "10.4", "0", "10.4", "16.84", "0.1", "      433 Eros (A898 PA)"],
            ["2024 YZ8", "3", "2460676.6", "2025-Jan-01 02:32", "0.05", "0.049", "0.051", "21.47", "21.4", "0", "23.68", "", "", "       (2024 YZ8)"],
            ["999P", "1", "2451544.6", "2000-Jan-02 02:48", "0.2", "0.19", "0.21", "5.0", "5.0", "0", "18.0", "", "", "       (999P)"],
            ["1234", "1", "2451544.6", "bad-date", "0.2", "0.19", "0.21", "5.0", "5.0", "0", "18.0", "", "", "       (1234)"],
        ],
    }


def _sbdb_payload() -> dict:
    return {
        "fields": ["pdes", "full_name", "H", "diameter", "pha", "class", "moid", "e", "q", "i"],
        "data": [
            ["433", "433 Eros", "10.40", "16.84", "N", "AMO", "0.149", "0.22", "1.13", "10.83"],
            ["2024 YZ8", "2024 YZ8", "23.68", None, "Y", "APO", "0.012", "0.4", "0.9", "5.0"],
            ["1234", "1234 Test", "18.0", None, "N", "APO", "0.2", "0.3", "0.9", "5.0"],
        ],
    }


# --------------------------------------------------------------------------------------
# Flattening
# --------------------------------------------------------------------------------------


def test_flatten_feed_payload_returns_earth_row_and_casts_types():
    rows = flatten_feed_payload(_feed_payload([_neo("1001", hazardous=True)]))
    assert len(rows) == 1
    row = rows[0]
    assert row["neo_reference_id"] == "1001"
    assert row["close_approach_date"] == "2026-11-02"
    assert row["absolute_magnitude_h"] == pytest.approx(21.5)
    assert row["diam_min_km"] == pytest.approx(0.12)
    assert row["diam_max_km"] == pytest.approx(0.27)
    assert row["rel_velocity_kps"] == pytest.approx(12.5)
    assert row["miss_distance_au"] == pytest.approx(0.0412)
    assert row["miss_distance_lunar"] == pytest.approx(16.03)
    assert row["miss_distance_km"] == pytest.approx(6163490.5)
    assert row["orbiting_body"] == "Earth"
    assert row["is_hazardous"] == 1
    assert isinstance(row["is_hazardous"], int)
    assert row["data_source"] == "neows"


def test_flatten_feed_filters_non_earth_and_skips_missing_fields():
    non_earth = _neo("2002")
    non_earth["close_approach_data"][0]["orbiting_body"] = "Mars"
    missing_h = _neo("3003", absolute_magnitude_h=None)
    missing_velocity = _neo("4004")
    missing_velocity["close_approach_data"][0]["relative_velocity"]["kilometers_per_second"] = "not-a-number"
    good = _neo("5005", hazardous=False)
    rows = flatten_feed_payload(_feed_payload([non_earth, missing_h, missing_velocity, good]))
    assert [row["neo_reference_id"] for row in rows] == ["5005"]
    assert rows[0]["is_hazardous"] == 0


def test_flatten_feed_handles_schema_drift_gracefully():
    assert flatten_feed_payload({}) == []
    assert flatten_feed_payload({"near_earth_objects": None}) == []
    assert flatten_feed_payload({"near_earth_objects": {"2026-11-02": "not-a-list"}}) == []
    assert flatten_browse_payload({}) == []
    assert flatten_browse_payload({"near_earth_objects": None}) == []


def test_flatten_browse_payload_handles_list_and_multiple_approaches():
    multi = _neo("6006")
    second = json.loads(json.dumps(multi["close_approach_data"][0]))
    second["close_approach_date"] = "2027-03-04"
    mars = json.loads(json.dumps(multi["close_approach_data"][0]))
    mars["orbiting_body"] = "Venus"
    mars["close_approach_date"] = "2028-01-01"
    multi["close_approach_data"].extend([second, mars])
    rows = flatten_browse_payload(_browse_payload([multi]))
    assert len(rows) == 2
    assert {row["close_approach_date"] for row in rows} == {"2026-11-02", "2027-03-04"}
    assert all(row["orbiting_body"] == "Earth" for row in rows)


def test_rows_to_flat_table_deduplicates_on_asteroid_and_date():
    rows = flatten_feed_payload(_feed_payload([_neo("7007"), _neo("7007"), _neo("8008")]))
    table = rows_to_flat_table(rows, source="neows")
    assert len(table) == 2
    assert set(table["neo_reference_id"]) == {"7007", "8008"}
    assert list(table.columns)[: len(["neo_reference_id", "name"])] == ["neo_reference_id", "name"]


# --------------------------------------------------------------------------------------
# HTTP retry, caching and rate-limit handling
# --------------------------------------------------------------------------------------


def test_http_get_json_retries_429_and_5xx_with_exponential_backoff(tmp_path: Path):
    session = FakeSession(
        [
            FakeResponse(429, text="rate limited", headers={"Retry-After": "1"}),
            FakeResponse(503, text="unavailable"),
            FakeResponse(200, {"ok": True}),
        ]
    )
    sleep = RecordingSleep()
    cache = tmp_path / "payload.json"
    payload = http_get_json("https://example.test/api", {"a": 1}, cache_path=cache, max_retries=4, backoff_base=4.0, session=session, sleep=sleep)
    assert payload == {"ok": True}
    assert len(session.calls) == 3
    # 429 honours Retry-After (1s); 503 uses exponential backoff (base * 2^1 = 8s).
    assert sleep.waits == [1.0, 8.0]
    assert cache.exists()
    assert json.loads(cache.read_text(encoding="utf-8")) == {"ok": True}


def test_http_get_json_uses_cache_without_network_call(tmp_path: Path):
    cache = tmp_path / "cached.json"
    cache.write_text(json.dumps({"cached": 42}), encoding="utf-8")
    session = FakeSession([])
    payload = http_get_json("https://example.test/api", {}, cache_path=cache, session=session)
    assert payload == {"cached": 42}
    assert session.calls == []


def test_http_get_json_refetches_corrupted_cache(tmp_path: Path):
    cache = tmp_path / "broken.json"
    cache.write_text("{not valid json", encoding="utf-8")
    session = FakeSession([FakeResponse(200, {"fresh": True})])
    payload = http_get_json("https://example.test/api", {}, cache_path=cache, session=session, sleep=RecordingSleep())
    assert payload == {"fresh": True}
    assert len(session.calls) == 1
    assert json.loads(cache.read_text(encoding="utf-8")) == {"fresh": True}


def test_http_get_json_raises_non_retryable_error_immediately():
    session = FakeSession([FakeResponse(400, text="bad request")])
    sleep = RecordingSleep()
    with pytest.raises(NonRetryableHTTPError) as excinfo:
        http_get_json("https://example.test/api", {}, max_retries=5, session=session, sleep=sleep)
    assert excinfo.value.status_code == 400
    assert len(session.calls) == 1
    assert sleep.waits == []


def test_http_get_json_exhausts_retries():
    session = FakeSession([FakeResponse(429), FakeResponse(429), FakeResponse(429)])
    sleep = RecordingSleep()
    with pytest.raises(RetryExhaustedError):
        http_get_json("https://example.test/api", {}, max_retries=3, backoff_base=2.0, max_backoff=3.0, session=session, sleep=sleep)
    assert len(session.calls) == 3
    assert sleep.waits == [2.0, 3.0]  # second wait 4s is capped at max_backoff=3s


def test_http_get_json_retries_network_exceptions():
    import requests

    session = FakeSession([requests.ConnectionError("connection reset"), FakeResponse(200, {"recovered": True})])
    sleep = RecordingSleep()
    payload = http_get_json("https://example.test/api", {}, max_retries=3, backoff_base=1.0, session=session, sleep=sleep)
    assert payload == {"recovered": True}
    assert sleep.waits == [1.0]


def test_neows_client_feed_chunking_and_browse_cache(tmp_path: Path):
    def feed_response(url, params=None, timeout=None):
        return FakeResponse(200, _feed_payload([_neo("9009", hazardous=True)], approach_date=params["start_date"]))

    session = FakeSession([])
    session.get = feed_response  # type: ignore[method-assign]
    client = NasaNeoWsClient(cache_dir=tmp_path, api_key="TEST_KEY", session=session, sleep=RecordingSleep(), base_url="https://example.test/neo/rest/v1")
    assert client.using_demo_key is False
    payloads = client.fetch_feed(date(2026, 11, 1), date(2026, 11, 10))
    assert len(payloads) == 2  # 2026-11-01..07 and 2026-11-08..10

    browse_session = FakeSession([FakeResponse(200, _browse_payload([_neo("1111")]))])
    browse_client = NasaNeoWsClient(cache_dir=tmp_path / "browse", api_key="TEST_KEY", session=browse_session, sleep=RecordingSleep(), base_url="https://example.test/neo/rest/v1")
    browse_client.fetch_browse_page(page=3, size=20)
    call = browse_session.calls[0]
    assert call["url"] == "https://example.test/neo/rest/v1/neo/browse"
    assert call["params"] == {"page": 3, "size": 20, "api_key": "TEST_KEY"}
    cached = tmp_path / "browse" / "browse" / "browse_page_0003_size_20.json"
    assert cached.exists()
    # Second call is served from cache (no new network call).
    browse_client.fetch_browse_page(page=3, size=20)
    assert len(browse_session.calls) == 1


def test_neows_client_rejects_feed_window_longer_than_seven_days(tmp_path: Path):
    client = NasaNeoWsClient(cache_dir=tmp_path, api_key="TEST_KEY", session=FakeSession([]), sleep=RecordingSleep())
    with pytest.raises(ValueError):
        client.fetch_feed_window(date(2026, 11, 1), date(2026, 11, 8))
    with pytest.raises(ValueError):
        client.fetch_browse_page(page=0, size=21)
    with pytest.raises(ValueError):
        client.fetch_browse_page(page=-1)


def test_missing_api_key_falls_back_to_demo_key_with_warning(monkeypatch):
    monkeypatch.delenv("NASA_API_KEY", raising=False)
    logger = logging.getLogger("test_ingest_key")
    logger.handlers.clear()
    records: list[logging.LogRecord] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    logger.addHandler(Capture())
    logger.setLevel(logging.WARNING)
    key, using_demo = get_nasa_api_key(logger)
    assert key == DEMO_KEY
    assert using_demo is True
    assert any("DEMO_KEY" in record.getMessage() for record in records)


def test_present_api_key_is_used_without_warning(monkeypatch):
    monkeypatch.setenv("NASA_API_KEY", "REGISTERED_TEST_KEY")
    logger = logging.getLogger("test_ingest_key_ok")
    logger.handlers.clear()
    records: list[logging.LogRecord] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    logger.addHandler(Capture())
    key, using_demo = get_nasa_api_key(logger)
    assert key == "REGISTERED_TEST_KEY"
    assert using_demo is False
    assert records == []


# --------------------------------------------------------------------------------------
# JPL CAD + SBDB join
# --------------------------------------------------------------------------------------


def test_build_jpl_flat_table_joins_pha_labels_and_estimates_diameters():
    table, stats = build_jpl_flat_table(_cad_payload(), _sbdb_payload())
    assert stats["cad_rows"] == 4
    assert stats["unmatched_designation"] == 1  # comet 999P is not in the NEO table
    assert stats["invalid_date"] == 1  # bad-date row
    assert stats["rows_built"] == 2
    assert len(table) == 2

    by_id = table.set_index("neo_reference_id")
    assert set(by_id.index) == {"433", "2024 YZ8"}
    assert int(by_id.loc["433", "is_hazardous"]) == 0
    assert int(by_id.loc["2024 YZ8", "is_hazardous"]) == 1
    assert by_id.loc["433", "close_approach_date"] == "2000-01-01"
    assert by_id.loc["433", "orbiting_body"] == "Earth"
    assert by_id.loc["433", "miss_distance_km"] == pytest.approx(0.1 * 149597870.7)
    assert by_id.loc["433", "miss_distance_lunar"] == pytest.approx(0.1 * 149597870.7 / 384400.0)
    assert by_id.loc["433", "moid_au"] == pytest.approx(0.149)
    assert by_id.loc["433", "eccentricity"] == pytest.approx(0.22)
    assert by_id.loc["433", "perihelion_au"] == pytest.approx(1.13)
    assert by_id.loc["433", "inclination_deg"] == pytest.approx(10.83)
    assert by_id.loc["2024 YZ8", "eccentricity"] == pytest.approx(0.4)
    assert by_id.loc["2024 YZ8", "perihelion_au"] == pytest.approx(0.9)
    assert by_id.loc["2024 YZ8", "inclination_deg"] == pytest.approx(5.0)
    # Diameter range comes from H with albedo 0.05-0.25 -> ratio sqrt(5).
    diam_min = float(by_id.loc["433", "diam_min_km"])
    diam_max = float(by_id.loc["433", "diam_max_km"])
    expected_min = 1329.0 / math.sqrt(0.25) * 10 ** (-0.2 * 10.4)
    assert diam_min == pytest.approx(expected_min, rel=1e-9)
    assert diam_max / diam_min == pytest.approx(math.sqrt(5.0), rel=1e-9)
    assert isinstance(np.float64(by_id.loc["433", "diam_min_km"]), float)
    # NeoWs rows keep the optional orbital columns as missing values.
    neows_table = rows_to_flat_table(flatten_feed_payload(_feed_payload([_neo("7007")])), source="neows")
    for column in ("moid_au", "eccentricity", "perihelion_au", "inclination_deg"):
        assert neows_table[column].isna().all()
