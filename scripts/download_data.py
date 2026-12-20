"""Download an auditable Yahoo Finance price snapshot and company metadata.

This script uses public HTTP endpoints and the Python standard library. The app
reads the saved snapshot, so downloading is not part of its normal startup.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import date, datetime, time, timezone
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import time as clock
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
UNIVERSE_URL = (
    "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/"
    "main/data/constituents.csv"
)
USER_AGENT = "Mozilla/5.0 (compatible; SI507StockNetwork/1.0; academic project)"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def get_bytes(url: str, retries: int = 3) -> bytes:
    """Retry temporary network failures, but fail on permanent HTTP errors."""
    for attempt in range(retries):
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=25) as response:
                return response.read()
        except HTTPError as exc:
            if exc.code not in {408, 429, 500, 502, 503, 504}:
                raise
            if attempt + 1 == retries:
                raise
        except (URLError, TimeoutError, OSError):
            if attempt + 1 == retries:
                raise
        clock.sleep(2 ** attempt)
    raise RuntimeError("No response received")


def get_universe(output: Path, refresh: bool) -> tuple[list[dict], dict]:
    cache = output / ".cache" / "universe.json"
    if cache.exists() and not refresh:
        cached = json.loads(cache.read_text())
        return cached["companies"], cached["provenance"]
    source_url = UNIVERSE_URL
    revision = None
    try:
        commits = json.loads(get_bytes(
            "https://api.github.com/repos/datasets/s-and-p-500-companies/"
            "commits?path=data/constituents.csv&per_page=1"
        ))
        revision = commits[0]["sha"]
        source_url = UNIVERSE_URL.replace("/main/", f"/{revision}/")
    except (HTTPError, URLError, TimeoutError, OSError, ValueError, KeyError, IndexError):
        # A raw-file hash still pins the content if the commit API is unavailable.
        pass
    raw = get_bytes(source_url)
    records = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    required = {"Symbol", "Security", "GICS Sector"}
    if not records or not required.issubset(records[0]):
        raise ValueError("Unexpected company-list schema")
    companies = []
    for row in records:
        symbol = row["Symbol"].strip().upper()
        companies.append({
            "ticker": symbol.replace(".", "-"),
            "index_symbol": symbol,
            "name": row["Security"].strip(),
            "sector": row["GICS Sector"].strip(),
            "sub_industry": row.get("GICS Sub-Industry", "").strip(),
        })
    companies.sort(key=lambda company: company["ticker"])
    if len({row["ticker"] for row in companies}) != len(companies):
        raise ValueError("Company metadata contains duplicate Yahoo tickers")
    provenance = {
        "url": source_url,
        "revision": revision,
        "sha256": sha256(raw),
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "upstream_source": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        "license": "CC BY-SA 4.0 (company metadata only)",
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"companies": companies, "provenance": provenance}, indent=2))
    return companies, provenance


def fetch_ticker(ticker: str, start: date, end: date, output: Path,
                 refresh: bool = False) -> tuple[list[tuple], dict]:
    period1 = int(datetime.combine(start, time.min, timezone.utc).timestamp())
    period2 = int(datetime.combine(end, time.min, timezone.utc).timestamp())
    query = urlencode({"period1": period1, "period2": period2, "interval": "1d",
                       "events": "div,splits", "includeAdjustedClose": "true"})
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(ticker, safe='')}?{query}"
    cache = output / ".cache" / f"{ticker}_{start}_{end}.json"
    from_cache = cache.exists() and not refresh
    raw = cache.read_bytes() if from_cache else get_bytes(url)
    try:
        rows, receipt = _parse_ticker_response(raw, ticker, start, end, url)
    except Exception:
        # A damaged or previously accepted malformed cache entry must not
        # make every later run fail. Preserve the error for this attempt;
        # the next call can fetch a new response.
        if from_cache:
            cache.unlink(missing_ok=True)
        raise
    if not from_cache:
        # Cache only after every parsing check and the usable-row check pass.
        # A failed refresh leaves any previously valid cache untouched.
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(raw)
    return rows, receipt


def _parse_ticker_response(raw: bytes, ticker: str, start: date, end: date,
                           url: str) -> tuple[list[tuple], dict]:
    """Validate a response and produce rows without changing the cache."""
    document = json.loads(raw)
    if document.get("chart", {}).get("error"):
        raise ValueError(str(document["chart"]["error"]))
    if not document.get("chart", {}).get("result"):
        raise ValueError("Yahoo returned an empty result")
    result = document["chart"]["result"][0]
    timestamps = result.get("timestamp", [])
    indicators = result["indicators"]
    if not indicators.get("adjclose"):
        raise ValueError("Adjusted close is absent; raw close is not substituted")
    adjusted = indicators["adjclose"][0]["adjclose"]
    quotes = indicators["quote"][0]
    closes = quotes.get("close", [])
    volumes = quotes.get("volume", [])
    if len(timestamps) != len(adjusted):
        raise ValueError("Price and timestamp arrays have different lengths")
    tz = ZoneInfo(result.get("meta", {}).get("exchangeTimezoneName", "America/New_York"))
    rows, skipped = [], 0
    seen = {}
    for index, timestamp in enumerate(timestamps):
        day = datetime.fromtimestamp(timestamp, timezone.utc).astimezone(tz).date()
        if not start <= day < end:
            continue
        price = adjusted[index]
        if price is None or not math.isfinite(float(price)) or float(price) <= 0:
            skipped += 1
            continue
        value = float(price)
        if day in seen:
            if seen[day] != value:
                raise ValueError(f"Conflicting provider prices on {day}")
            continue
        seen[day] = value
        close = closes[index] if index < len(closes) else None
        volume = volumes[index] if index < len(volumes) else None
        rows.append((day.isoformat(), ticker, value, close, volume))
    if not rows:
        raise ValueError("No usable adjusted daily prices in requested interval")
    rows.sort()
    receipt = {
        "ticker": ticker, "url": url, "response_sha256": sha256(raw),
        "records": len(rows), "first_date": rows[0][0], "last_date": rows[-1][0],
        "skipped_missing_or_invalid_prices": skipped,
        "currency": result.get("meta", {}).get("currency"),
        "exchange_timezone": str(tz),
    }
    return rows, receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2021-01-01", help="Inclusive ISO date")
    parser.add_argument("--end", default="2026-12-01", help="Exclusive ISO date")
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    parser.add_argument("--limit", type=int, help="Download an alphabetic subset for a quick check")
    parser.add_argument("--tickers", help="Comma-separated Yahoo tickers from the source universe")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--refresh", action="store_true", help="Ignore HTTP response cache")
    args = parser.parse_args(argv)
    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    if start >= end or not 1 <= args.workers <= 8:
        parser.error("Require start < end and 1 <= workers <= 8")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    companies, metadata_source = get_universe(output, args.refresh)
    full_universe_count = len(companies)
    if args.tickers:
        requested = {ticker.strip().upper().replace(".", "-") for ticker in args.tickers.split(",")}
        unknown = requested - {company["ticker"] for company in companies}
        if unknown:
            parser.error(f"Tickers absent from source universe: {sorted(unknown)}")
        companies = [company for company in companies if company["ticker"] in requested]
    if args.limit:
        companies = companies[:args.limit]
    print(f"Downloading {len(companies)} tickers, {start} <= date < {end}", flush=True)
    rows, receipts, failures = [], [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(fetch_ticker, company["ticker"], start, end, output,
                             args.refresh): company["ticker"] for company in companies}
        for completed, future in enumerate(as_completed(tasks), start=1):
            ticker = tasks[future]
            try:
                ticker_rows, receipt = future.result()
                rows.extend(ticker_rows)
                receipts.append(receipt)
            except Exception as exc:
                failures.append({"ticker": ticker, "error": f"{type(exc).__name__}: {exc}"})
                print(f"Failed {ticker}: {exc}", flush=True)
            if completed % 25 == 0 or completed == len(tasks):
                print(f"{completed}/{len(tasks)} checked; {len(receipts)} successful; "
                      f"{len(rows):,} price records", flush=True)
    (output / "download_failures.json").write_text(json.dumps(failures, indent=2))
    if not rows or len(receipts) < 0.9 * len(companies):
        print("Too many downloads failed. Existing prices were left unchanged; retry using the cache.",
              file=sys.stderr)
        return 1
    rows.sort(key=lambda row: (row[0], row[1]))
    temporary = output / "prices.csv.gz.tmp"
    with temporary.open("wb") as raw_file:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_file, mtime=0) as zipped:
            with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as text_file:
                writer = csv.writer(text_file)
                writer.writerow(["date", "ticker", "adj_close", "close", "volume"])
                writer.writerows(rows)
    temporary.replace(output / "prices.csv.gz")
    with (output / "universe.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["ticker", "index_symbol", "name", "sector", "sub_industry"])
        writer.writeheader()
        writer.writerows(companies)
    manifest = {
        "schema_version": 1,
        "source": "Yahoo Finance chart endpoint, adjusted daily closing prices",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_start": str(start), "requested_end_exclusive": str(end),
        "actual_start": rows[0][0], "actual_end": rows[-1][0],
        "records": len(rows), "ticker_count": len(receipts),
        "requested_tickers": len(companies), "source_universe_count": full_universe_count,
        "missing_price_rows_skipped": sum(r["skipped_missing_or_invalid_prices"] for r in receipts),
        "failed_tickers": failures,
        "prices_sha256": sha256((output / "prices.csv.gz").read_bytes()),
        "universe_sha256": sha256((output / "universe.csv").read_bytes()),
        "metadata_source": metadata_source,
        "price_adjustment": "Provider adjclose array; no fallback to unadjusted close",
        "universe_caveat": "Constituents at metadata retrieval, not a point-in-time historical universe",
        "ticker_downloads": sorted(receipts, key=lambda item: item["ticker"]),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Saved {len(rows):,} records for {len(receipts)} tickers to {output / 'prices.csv.gz'}", flush=True)
    print(f"Actual dates: {rows[0][0]} through {rows[-1][0]}", flush=True)
    print(f"Failed tickers: {len(failures)}; see data/download_failures.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
