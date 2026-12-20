"""Portfolio arithmetic, fair comparison dates, and informative failure cases."""

from dataclasses import FrozenInstanceError

import numpy as np
import pandas as pd
import pytest

from stocknet.portfolio import compare_portfolios


def return_frame(columns):
    length = len(next(iter(columns.values())))
    return pd.DataFrame(columns, index=pd.date_range("2024-01-01", periods=length))


def test_daily_rebalanced_equal_weights_and_sample_volatility():
    returns = return_frame({"AAA": [0.1, -0.1, 0.2, 0], "BBB": [-0.1, 0.1, 0, 0.2]})
    result = compare_portfolios(returns, {"pair": ["AAA", "BBB"]}, min_observations=2)["pair"]

    # Equal weights each day produce 0, 0, 10%, 10%, rather than buy-and-hold weights.
    assert result.cumulative_return == pytest.approx(0.21)
    assert result.annualized_volatility == pytest.approx(
        np.std([0, 0, 0.1, 0.1], ddof=1) * np.sqrt(252)
    )
    assert result.mean_correlation == pytest.approx(-0.6)
    assert result.max_drawdown == pytest.approx(0)
    assert result.n_observations == 4
    assert result.start == "2024-01-01"
    assert result.end == "2024-01-04"
    assert set(result.tickers) == {"AAA", "BBB"}


def test_correlation_averages_distinct_pairs_without_the_diagonal():
    returns = return_frame(
        {"AAA": [-0.1, 0, 0.1, 0.2], "BBB": [0.2, 0.1, 0, -0.1],
         "CCC": [-0.1, 0.1, -0.1, 0.1]}
    )
    result = compare_portfolios(
        returns, {"three": ["AAA", "BBB", "CCC"]}, min_observations=2
    )["three"]
    # AB=-1, AC=-BC, so the mean of the three distinct pairs is -1/3.
    assert result.mean_correlation == pytest.approx(-1 / 3)


def test_correlations_below_the_network_threshold_are_still_used():
    returns = return_frame(
        {"AAA": [-0.02, -0.01, 0, 0.01, 0.02], "BBB": [0, -0.05, 0, 0.05, 0]}
    )
    result = compare_portfolios(returns, {"pair": ["AAA", "BBB"]}, min_observations=2)["pair"]
    assert result.mean_correlation == pytest.approx(1 / np.sqrt(5))


def test_all_portfolios_use_the_same_complete_case_dates():
    returns = return_frame(
        {
            "AAA": [0.1, 0.2, -0.1, 0.05, 0.03, 0.04],
            "BBB": [0.01, np.nan, 0.02, 0.04, np.nan, 0.06],
            "CCC": [np.nan, 0.02, 0.03, 0.04, 0.05, 0.06],
        }
    )
    results = compare_portfolios(
        returns, {"pair": ["AAA", "BBB"], "single": ["CCC"]}, min_observations=3
    )
    for result in results.values():
        assert (result.n_observations, result.start, result.end) == (
            3, "2024-01-03", "2024-01-06"
        )
    assert results["pair"].cumulative_return == pytest.approx(0.96 * 1.045 * 1.05 - 1)
    assert results["single"].cumulative_return == pytest.approx(1.03 * 1.04 * 1.06 - 1)
    assert results["single"].mean_correlation is None


@pytest.mark.parametrize(
    "series,expected", [([-0.1, 0.05, 0.1], -0.1), ([0.2, -0.25, 0.1], -0.25)]
)
def test_drawdown_includes_initial_wealth_and_later_peaks(series, expected):
    result = compare_portfolios(
        return_frame({"AAA": series}), {"single": ["AAA"]}, min_observations=2
    )["single"]
    assert result.max_drawdown == pytest.approx(expected)


def test_single_stock_result_is_immutable_and_has_no_pair_correlation():
    result = compare_portfolios(
        return_frame({"AAA": [0.01, -0.02, 0.03]}), {"single": ["AAA"]}, min_observations=2
    )["single"]
    assert result.mean_correlation is None
    with pytest.raises(FrozenInstanceError):
        result.n_observations = 99


def test_undefined_pair_correlations_are_not_silently_ignored():
    returns = return_frame(
        {"AAA": [0.01, 0.01, 0.01, 0.01], "BBB": [0.02, -0.01, 0.04, 0.03],
         "CCC": [0.04, -0.02, 0.08, 0.06]}
    )
    result = compare_portfolios(
        returns, {"mixed": ["AAA", "BBB", "CCC"]}, min_observations=2
    )["mixed"]
    assert result.mean_correlation is None


@pytest.mark.parametrize(
    "portfolios", [{}, {"empty": []}, {"duplicate": ["AAA", "AAA"]}, {"unknown": ["ZZZ"]}],
    ids=["no_portfolios", "no_tickers", "duplicate_ticker", "unknown_ticker"],
)
def test_invalid_portfolio_selections_are_rejected(portfolios):
    with pytest.raises((ValueError, KeyError)):
        compare_portfolios(
            return_frame({"AAA": [0.01, 0.02, 0.03]}), portfolios, min_observations=2
        )


def test_too_few_common_dates_are_rejected_even_if_each_stock_has_enough():
    returns = return_frame(
        {"AAA": [0.01, 0.02, np.nan], "BBB": [np.nan, 0.03, 0.04]}
    )
    with pytest.raises(ValueError):
        compare_portfolios(returns, {"a": ["AAA"], "b": ["BBB"]}, min_observations=2)


def test_infinite_returns_and_invalid_observation_minimum_are_rejected():
    returns = return_frame({"AAA": [0.01, 0.02, 0.03]})
    with pytest.raises(ValueError):
        compare_portfolios(returns, {"a": ["AAA"]}, min_observations=1)
    returns.iloc[1, 0] = np.inf
    with pytest.raises(ValueError):
        compare_portfolios(returns, {"a": ["AAA"]}, min_observations=2)
