"""Small, synthetic HTTP payloads test parsing without contacting Yahoo."""

from datetime import date, datetime, timezone
import json

import pytest

from scripts import download_data


def payload(adjusted):
    timestamps = [int(datetime(2025, 1, day, 14, 30, tzinfo=timezone.utc).timestamp()) for day in [6, 7, 8]]
    return {"chart": {"error": None, "result": [{
        "meta": {"currency": "USD", "exchangeTimezoneName": "America/New_York"},
        "timestamp": timestamps,
        "indicators": {"adjclose": [{"adjclose": adjusted}],
                       "quote": [{"close": [100, 102, 104], "volume": [10, 20, 30]}]},
    }]}}


def test_download_uses_adjusted_price_and_filters_missing_rows(monkeypatch, tmp_path):
    monkeypatch.setattr(download_data, "get_bytes", lambda url: json.dumps(payload([90, None, 94])).encode())
    rows, receipt = download_data.fetch_ticker("TEST", date(2025, 1, 6), date(2025, 1, 9), tmp_path)
    assert [(row[0], row[2]) for row in rows] == [("2025-01-06", 90), ("2025-01-08", 94)]
    assert receipt["skipped_missing_or_invalid_prices"] == 1


def test_download_does_not_silently_substitute_raw_close(monkeypatch, tmp_path):
    document = payload([90, 92, 94])
    del document["chart"]["result"][0]["indicators"]["adjclose"]
    monkeypatch.setattr(download_data, "get_bytes", lambda url: json.dumps(document).encode())
    with pytest.raises(ValueError, match="Adjusted close"):
        download_data.fetch_ticker("TEST", date(2025, 1, 6), date(2025, 1, 9), tmp_path)
    assert not (tmp_path / ".cache" / "TEST_2025-01-06_2025-01-09.json").exists()


def test_download_end_date_is_exclusive(monkeypatch, tmp_path):
    monkeypatch.setattr(download_data, "get_bytes", lambda url: json.dumps(payload([90, 92, 94])).encode())
    rows, _ = download_data.fetch_ticker("TEST", date(2025, 1, 6), date(2025, 1, 8), tmp_path)
    assert [row[0] for row in rows] == ["2025-01-06", "2025-01-07"]


def test_download_rejects_mismatched_timestamp_and_price_arrays(monkeypatch, tmp_path):
    monkeypatch.setattr(download_data, "get_bytes", lambda url: json.dumps(payload([90, 92])).encode())
    with pytest.raises(ValueError, match="different lengths"):
        download_data.fetch_ticker("TEST", date(2025, 1, 6), date(2025, 1, 9), tmp_path)
    assert not (tmp_path / ".cache" / "TEST_2025-01-06_2025-01-09.json").exists()


def test_download_does_not_cache_a_response_without_usable_prices(monkeypatch, tmp_path):
    raw = json.dumps(payload([None, None, None])).encode()
    monkeypatch.setattr(download_data, "get_bytes", lambda url: raw)
    with pytest.raises(ValueError, match="No usable"):
        download_data.fetch_ticker("TEST", date(2025, 1, 6), date(2025, 1, 9), tmp_path)
    assert not (tmp_path / ".cache" / "TEST_2025-01-06_2025-01-09.json").exists()


@pytest.mark.parametrize("bad_raw", [
    b"not valid JSON",
    json.dumps({"chart": {"error": None, "result": []}}).encode(),
    json.dumps(payload([90, 92])).encode(),
    json.dumps(payload([None, None, None])).encode(),
])
def test_invalid_cached_response_is_evicted_and_next_call_recovers(monkeypatch, tmp_path, bad_raw):
    cache = tmp_path / ".cache" / "TEST_2025-01-06_2025-01-09.json"
    cache.parent.mkdir()
    cache.write_bytes(bad_raw)
    raw = json.dumps(payload([90, 92, 94])).encode()
    calls = []

    def fetch(url):
        calls.append(url)
        return raw

    monkeypatch.setattr(download_data, "get_bytes", fetch)
    with pytest.raises(ValueError):
        download_data.fetch_ticker("TEST", date(2025, 1, 6), date(2025, 1, 9), tmp_path)
    assert not cache.exists()
    assert calls == []

    rows, receipt = download_data.fetch_ticker("TEST", date(2025, 1, 6), date(2025, 1, 9), tmp_path)
    assert len(calls) == 1
    assert len(rows) == receipt["records"] == 3
    assert receipt["response_sha256"] == download_data.sha256(raw)
    assert cache.read_bytes() == raw


def test_valid_cached_response_is_reused_with_the_same_receipt(monkeypatch, tmp_path):
    raw = json.dumps(payload([90, None, 94])).encode()
    monkeypatch.setattr(download_data, "get_bytes", lambda url: raw)
    original = download_data.fetch_ticker("TEST", date(2025, 1, 6), date(2025, 1, 9), tmp_path)

    def unexpected_request(url):
        pytest.fail("A valid cached response should not cause another HTTP request")

    monkeypatch.setattr(download_data, "get_bytes", unexpected_request)
    assert download_data.fetch_ticker("TEST", date(2025, 1, 6), date(2025, 1, 9), tmp_path) == original


def test_failed_refresh_preserves_previously_valid_cache(monkeypatch, tmp_path):
    raw = json.dumps(payload([90, 92, 94])).encode()
    monkeypatch.setattr(download_data, "get_bytes", lambda url: raw)
    original = download_data.fetch_ticker("TEST", date(2025, 1, 6), date(2025, 1, 9), tmp_path)
    monkeypatch.setattr(download_data, "get_bytes", lambda url: json.dumps(payload([90, 92])).encode())
    with pytest.raises(ValueError, match="different lengths"):
        download_data.fetch_ticker("TEST", date(2025, 1, 6), date(2025, 1, 9), tmp_path, refresh=True)
    assert download_data.fetch_ticker("TEST", date(2025, 1, 6), date(2025, 1, 9), tmp_path) == original
