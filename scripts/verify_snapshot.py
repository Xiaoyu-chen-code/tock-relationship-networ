"""Check the bundled data files against their recorded hashes and row counts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stocknet.data import PriceDataset


def main() -> None:
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    for filename, field in [("prices.csv.gz", "prices_sha256"), ("universe.csv", "universe_sha256")]:
        actual = hashlib.sha256((ROOT / "data" / filename).read_bytes()).hexdigest()
        if actual != manifest[field]:
            raise ValueError(f"{filename}: SHA-256 does not match manifest.json")
    dataset = PriceDataset.from_csv(ROOT / "data/prices.csv.gz", ROOT / "data/universe.csv")
    if dataset.audit["price_records"] != manifest["records"]:
        raise ValueError("The loaded price-record count differs from the manifest")
    if len(dataset.tickers) != manifest["ticker_count"]:
        raise ValueError("The loaded ticker count differs from the manifest")
    if dataset.audit["date_start"] != manifest["actual_start"] or dataset.audit["date_end"] != manifest["actual_end"]:
        raise ValueError("The loaded date range differs from the manifest")
    print("Snapshot hashes, schema, record count, ticker count and date range verified.")
    print(json.dumps(dataset.audit, indent=2))


if __name__ == "__main__":
    main()
