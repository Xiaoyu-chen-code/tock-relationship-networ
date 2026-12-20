"""Read price snapshots and compute returns without filling missing prices."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


class DataValidationError(ValueError):
    """The input does not satisfy the project's data contract."""


def _ticker(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DataValidationError("Every ticker must be a nonempty string.")
    result = value.strip().upper()
    if any(character.isspace() for character in result):
        raise DataValidationError(f"Ticker contains whitespace: {value!r}")
    return result


def _minimum(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 2:
        raise DataValidationError("min_observations must be an integer of at least 2.")
    return int(value)


def _numeric_returns(returns: pd.DataFrame) -> pd.DataFrame:
    """Keep missing observations, but reject ambiguous labels and infinities."""
    if not isinstance(returns, pd.DataFrame):
        raise DataValidationError("Returns must be a pandas DataFrame.")
    if not returns.columns.is_unique:
        raise DataValidationError("Return columns must have unique ticker labels.")
    try:
        numeric = returns.astype(float)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("Returns must be numeric or missing.") from exc
    if np.isinf(numeric.to_numpy()).any():
        raise DataValidationError("Returns cannot contain infinity.")
    return numeric


def _metadata_frame(metadata: pd.DataFrame | None, tickers: list[str]) -> pd.DataFrame:
    if metadata is None:
        result = pd.DataFrame(index=pd.Index(tickers, name="ticker"))
    else:
        result = metadata.copy()
        if "ticker" not in result.columns:
            if isinstance(result.index, pd.RangeIndex):
                raise DataValidationError("Metadata needs a ticker column or ticker index.")
            result = result.rename_axis("ticker").reset_index()
        result["ticker"] = result["ticker"].map(_ticker)
        result = result.drop_duplicates()
        if result["ticker"].duplicated().any():
            raise DataValidationError("Conflicting metadata rows for the same ticker.")
        result = result.set_index("ticker").reindex(tickers)
    if "name" not in result:
        result["name"] = result.index
    if "sector" not in result:
        result["sector"] = "Unknown"
    result["name"] = result["name"].replace(r"^\s*$", np.nan, regex=True)
    result["name"] = result["name"].fillna(pd.Series(result.index, index=result.index))
    result["sector"] = result["sector"].replace(r"^\s*$", np.nan, regex=True).fillna("Unknown")
    return result


def _date_bound(value: object | None) -> pd.Timestamp | None:
    if value is None:
        return None
    try:
        parsed = pd.Timestamp(value)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(f"Invalid date bound: {value!r}") from exc
    if pd.isna(parsed):
        raise DataValidationError("Date bounds cannot be missing.")
    if parsed.tz is not None:
        parsed = parsed.tz_convert("UTC").tz_localize(None)
    return parsed.normalize()


@dataclass(frozen=True)
class PriceDataset:
    """A validated daily price panel created with ``from_csv`` or ``from_frame``.

    Prices are positive, dates and tickers are unique and sorted, and missing
    ticker/date combinations stay NaN. Callers should treat exposed frames as
    read-only; methods return new frames rather than altering this snapshot.
    """

    prices: pd.DataFrame
    metadata: pd.DataFrame
    audit: dict

    @property
    def tickers(self) -> tuple[str, ...]:
        return tuple(self.prices.columns)

    @classmethod
    def from_csv(cls, path: str | Path, metadata_path: str | Path | None = None) -> "PriceDataset":
        frame = pd.read_csv(path, dtype={"ticker": "string"})
        metadata = pd.read_csv(metadata_path) if metadata_path is not None else None
        return cls.from_frame(frame, metadata)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, metadata: pd.DataFrame | None = None) -> "PriceDataset":
        if not isinstance(frame, pd.DataFrame):
            raise DataValidationError("Price data must be a pandas DataFrame.")
        required = {"date", "ticker", "adj_close"}
        missing = required.difference(frame.columns)
        if missing:
            raise DataValidationError(f"Missing price columns: {', '.join(sorted(missing))}")
        if frame.empty:
            raise DataValidationError("The price dataset is empty.")
        data = frame[["date", "ticker", "adj_close"]].copy()
        input_rows = len(data)
        data["ticker"] = data["ticker"].map(_ticker)
        # Numeric dates would be interpreted as nanoseconds since 1970, which
        # is not the date format promised by the source contract.
        if data["date"].map(lambda value: isinstance(value, (int, float, np.number))).any():
            raise DataValidationError("Dates must be date strings or datetime values, not numbers.")
        parsed = pd.to_datetime(data["date"], format="mixed", errors="coerce", utc=True)
        if parsed.isna().any():
            raise DataValidationError("Price data contains an invalid or missing date.")
        data["date"] = parsed.dt.tz_convert(None).dt.normalize()
        data["adj_close"] = pd.to_numeric(data["adj_close"], errors="coerce")
        values = data["adj_close"].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise DataValidationError("Adjusted prices must be finite positive numbers; missing prices are omitted rows.")
        data = data.drop_duplicates(["date", "ticker", "adj_close"])
        duplicates_removed = input_rows - len(data)
        if data.duplicated(["date", "ticker"]).any():
            raise DataValidationError("Conflicting adjusted prices for the same ticker and date.")
        prices = data.pivot(index="date", columns="ticker", values="adj_close")
        prices = prices.sort_index().sort_index(axis=1).astype(float)
        tickers = list(prices.columns)
        audit = {
            "input_rows": input_rows,
            "duplicate_rows_removed": duplicates_removed,
            "price_records": len(data),
            "tickers": len(tickers),
            "trading_dates": len(prices),
            "missing_price_cells": int(prices.isna().sum().sum()),
            "date_start": prices.index[0].date().isoformat(),
            "date_end": prices.index[-1].date().isoformat(),
        }
        return cls(prices, _metadata_frame(metadata, tickers), audit)

    def daily_returns(self, start=None, end=None, tickers: Iterable[str] | None = None) -> pd.DataFrame:
        """Simple returns ending within the inclusive date window.

        Returns are calculated before slicing, so the first selected date can
        use the prior day's price. A missing price makes both its own return
        and the next grid date's return missing; no price is carried forward.
        """
        start_date, end_date = _date_bound(start), _date_bound(end)
        if start_date is not None and end_date is not None and start_date > end_date:
            raise DataValidationError("The start date must not be after the end date.")
        result = self.prices.pct_change(fill_method=None)
        if tickers is not None:
            requested = [_ticker(tickers)] if isinstance(tickers, str) else [_ticker(t) for t in tickers]
            if not requested or len(set(requested)) != len(requested):
                raise DataValidationError("Select at least one ticker, without duplicates.")
            unknown = sorted(set(requested).difference(self.tickers))
            if unknown:
                raise KeyError(f"Unknown tickers: {', '.join(unknown)}")
            result = result.loc[:, requested]
        if start_date is not None:
            result = result.loc[result.index >= start_date]
        if end_date is not None:
            result = result.loc[result.index <= end_date]
        return result.copy()


def correlation_matrix(returns: pd.DataFrame, min_observations: int = 60) -> pd.DataFrame:
    """Pairwise Pearson correlations; undefined estimates remain NaN.

    Each pair needs at least ``min_observations`` shared nonmissing returns.
    Constant series have no defined correlation and are not replaced by zero.
    """
    minimum = _minimum(min_observations)
    return _numeric_returns(returns).corr(method="pearson", min_periods=minimum)
