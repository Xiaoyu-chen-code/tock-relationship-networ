"""Historical, equal-weight portfolio comparisons on shared observations."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime

import numpy as np
import pandas as pd

from .data import DataValidationError, _minimum, _numeric_returns, _ticker


@dataclass(frozen=True)
class PortfolioMetrics:
    """Historical metrics for daily rebalanced equal weights, without costs.

    ``max_drawdown`` is nonpositive, and all portfolios in one comparison use
    identical dates. ``mean_correlation`` is None for one stock or if any
    selected pair has undefined correlation, such as a constant return series.
    """

    tickers: tuple[str, ...]
    n_observations: int
    start: str
    end: str
    mean_correlation: float | None
    annualized_volatility: float
    cumulative_return: float
    max_drawdown: float


def _date_label(value: object) -> str:
    if isinstance(value, (pd.Timestamp, np.datetime64, date, datetime)):
        return pd.Timestamp(value).date().isoformat()
    return str(value)


def compare_portfolios(
    returns: pd.DataFrame,
    portfolios: dict[str, list[str]],
    min_observations: int = 30,
) -> dict[str, PortfolioMetrics]:
    """Compare portfolios after a single complete-case alignment across all stocks.

    Missing observations may be present, but infinities and simple returns
    below -100% are invalid. Pair correlations use the full aligned data, not
    thresholded graph edges. No portfolio gets a different comparison window.
    """
    minimum = _minimum(min_observations)
    numeric = _numeric_returns(returns)
    if not numeric.index.is_unique:
        raise DataValidationError("Return observations must have unique date labels.")
    if not isinstance(portfolios, dict) or not portfolios:
        raise DataValidationError("Provide at least one named portfolio.")
    selections: dict[str, tuple[str, ...]] = {}
    for name, tickers in portfolios.items():
        if not isinstance(name, str) or not name.strip():
            raise DataValidationError("Portfolio names must be nonempty strings.")
        if isinstance(tickers, str):
            raise DataValidationError("Each portfolio must contain a list of tickers.")
        try:
            selected = tuple(_ticker(ticker) for ticker in tickers)
        except TypeError as exc:
            raise DataValidationError("Each portfolio must contain a list of tickers.") from exc
        if not selected or len(set(selected)) != len(selected):
            raise DataValidationError("A portfolio needs at least one ticker and cannot repeat a ticker.")
        unknown = sorted(set(selected).difference(numeric.columns))
        if unknown:
            raise KeyError(f"Unknown tickers: {', '.join(unknown)}")
        selections[name] = selected
    union = sorted({ticker for selected in selections.values() for ticker in selected})
    selected_data = numeric.loc[:, union]
    if (selected_data < -1).any().any():
        raise DataValidationError("Simple returns cannot be below -100%.")
    aligned = selected_data.dropna(how="any").sort_index()
    if len(aligned) < minimum:
        raise DataValidationError(
            f"Only {len(aligned)} shared return observations; at least {minimum} are required."
        )
    results: dict[str, PortfolioMetrics] = {}
    for name, selected in selections.items():
        stock_returns = aligned.loc[:, list(selected)]
        daily = stock_returns.mean(axis=1)
        wealth = (1 + daily).cumprod().to_numpy()
        if not np.isfinite(wealth).all():
            raise DataValidationError("The cumulative return overflowed; inspect the input returns.")
        peaks = np.maximum.accumulate(np.concatenate(([1.0], wealth)))[1:]
        drawdowns = wealth / peaks - 1
        mean_correlation = None
        if len(selected) > 1:
            correlations = stock_returns.corr().to_numpy()
            pairs = correlations[np.triu_indices(len(selected), k=1)]
            if np.isfinite(pairs).all():
                mean_correlation = float(pairs.mean())
        results[name] = PortfolioMetrics(
            tickers=selected,
            n_observations=len(aligned),
            start=_date_label(aligned.index[0]),
            end=_date_label(aligned.index[-1]),
            mean_correlation=mean_correlation,
            annualized_volatility=float(daily.std(ddof=1) * np.sqrt(252)),
            cumulative_return=float(wealth[-1] - 1),
            max_drawdown=float(min(0.0, drawdowns.min())),
        )
    return results
