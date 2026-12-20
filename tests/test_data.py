"""Data contracts, using small synthetic price series with known returns."""

import numpy as np
import pandas as pd
import pytest

from stocknet.data import DataValidationError, PriceDataset, correlation_matrix


def price_frame(rows):
    return pd.DataFrame(rows, columns=["date", "ticker", "adj_close"])


def test_loader_sorts_normalizes_and_collapses_exact_duplicates():
    frame = price_frame(
        [
            ("2024-01-03", "BBB", 121),
            ("2024-01-01", "aaa", 100),
            ("2024-01-02", "AAA", 110),
            ("2024-01-01", "BBB", 100),
            ("2024-01-03", "AAA", 121),
            ("2024-01-03", "AAA", 121),
        ]
    )
    data = PriceDataset.from_frame(frame)

    assert data.tickers == ("AAA", "BBB")
    assert data.prices.index.tolist() == list(pd.date_range("2024-01-01", periods=3))
    assert data.prices.shape == (3, 2)
    np.testing.assert_allclose(data.prices["AAA"], [100, 110, 121])
    assert pd.isna(data.prices.loc["2024-01-02", "BBB"])
    assert isinstance(data.audit, dict)


def test_csv_loader_matches_frame_loader(tmp_path):
    frame = price_frame(
        [("2024-01-02", "AAA", 110), ("2024-01-01", "AAA", 100)]
    )
    path = tmp_path / "prices.csv"
    frame.to_csv(path, index=False)
    pd.testing.assert_frame_equal(
        PriceDataset.from_csv(path).prices,
        PriceDataset.from_frame(frame).prices,
    )


def test_conflicting_duplicate_prices_are_rejected():
    frame = price_frame(
        [("2024-01-01", "AAA", 100), ("2024-01-01", "AAA", 101)]
    )
    with pytest.raises(DataValidationError):
        PriceDataset.from_frame(frame)


@pytest.mark.parametrize("price", [None, "not a price", 0, -1, np.inf, -np.inf])
def test_unusable_prices_are_rejected_instead_of_silently_dropped(price):
    with pytest.raises(DataValidationError):
        PriceDataset.from_frame(price_frame([("2024-01-01", "AAA", price)]))


@pytest.mark.parametrize(
    "date,ticker",
    [("2024-02-30", "AAA"), ("2024-01-01", ""), ("2024-01-01", "   ")],
)
def test_invalid_dates_and_blank_tickers_are_rejected(date, ticker):
    with pytest.raises(DataValidationError):
        PriceDataset.from_frame(price_frame([(date, ticker, 100)]))


def test_returns_use_chronological_prices_and_are_calculated_before_date_filter():
    data = PriceDataset.from_frame(
        price_frame(
            [
                ("2024-01-03", "AAA", 99),
                ("2024-01-01", "AAA", 100),
                ("2024-01-04", "AAA", 99),
                ("2024-01-02", "AAA", 110),
            ]
        )
    )
    np.testing.assert_allclose(
        data.daily_returns()["AAA"], [np.nan, 0.1, -0.1, 0], equal_nan=True
    )
    selected = data.daily_returns(start="2024-01-03", end="2024-01-03")
    assert selected.index.tolist() == [pd.Timestamp("2024-01-03")]
    assert selected.iloc[0, 0] == pytest.approx(-0.1)


def test_missing_prices_are_not_filled_or_bridged_even_after_ticker_selection():
    # BBB supplies the union-grid date missing from AAA's own history.
    data = PriceDataset.from_frame(
        price_frame(
            [
                ("2024-01-01", "AAA", 100),
                ("2024-01-03", "AAA", 121),
                ("2024-01-04", "AAA", 133.1),
                ("2024-01-01", "BBB", 50),
                ("2024-01-02", "BBB", 55),
                ("2024-01-03", "BBB", 60),
                ("2024-01-04", "BBB", 66),
            ]
        )
    )
    result = data.daily_returns(tickers=["AAA"])
    assert result.index.tolist() == list(pd.date_range("2024-01-01", periods=4))
    np.testing.assert_allclose(
        result["AAA"], [np.nan, np.nan, np.nan, 0.1], equal_nan=True
    )


def test_invalid_date_range_and_unknown_ticker_are_rejected():
    data = PriceDataset.from_frame(price_frame([("2024-01-01", "AAA", 100)]))
    with pytest.raises(ValueError):
        data.daily_returns(start="2024-01-03", end="2024-01-01")
    with pytest.raises((ValueError, KeyError)):
        data.daily_returns(tickers=["UNKNOWN"])


def test_pearson_correlations_preserve_sign_labels_and_unusable_pairs():
    returns = pd.DataFrame(
        {
            "rising": [0, 0.1, 0.2, 0.3],
            "scaled": [0, 0.2, 0.4, 0.6],
            "opposite": [0, -0.1, -0.2, -0.3],
            "constant": [0.1, 0.1, 0.1, 0.1],
            "short": [np.nan, np.nan, 0.2, 0.3],
        }
    )
    result = correlation_matrix(returns, min_observations=3)
    assert result.index.tolist() == list(returns.columns)
    assert result.columns.tolist() == list(returns.columns)
    assert result.loc["rising", "scaled"] == pytest.approx(1)
    assert result.loc["rising", "opposite"] == pytest.approx(-1)
    assert result.loc["constant"].isna().all()
    assert result.loc["short"].isna().all()


def test_correlation_rejects_infinity_and_too_small_minimum():
    returns = pd.DataFrame({"AAA": [0.1, 0.2, 0.3]})
    with pytest.raises(ValueError):
        correlation_matrix(returns, min_observations=1)
    returns.iloc[1, 0] = np.inf
    with pytest.raises(ValueError):
        correlation_matrix(returns, min_observations=2)
