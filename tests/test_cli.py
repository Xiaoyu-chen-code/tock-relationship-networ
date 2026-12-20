"""Check that terminal requests reach the same graph and portfolio calculations."""

import json

import pytest

from stocknet.cli import main


@pytest.fixture
def snapshot(tmp_path):
    """A and B have identical returns. C moves in the opposite direction."""
    prices = tmp_path / "prices.csv"
    prices.write_text(
        "date,ticker,adj_close\n"
        "2025-01-02,A,100\n2025-01-02,B,200\n2025-01-02,C,100\n"
        "2025-01-03,A,110\n2025-01-03,B,220\n2025-01-03,C,90\n"
        "2025-01-06,A,99\n2025-01-06,B,198\n2025-01-06,C,99\n",
        encoding="utf-8",
    )
    labels = tmp_path / "labels.csv"
    labels.write_text("ticker,name\nA,Alpha\nB,Beta\nC,Gamma\n", encoding="utf-8")
    return ["--data", str(prices), "--metadata", str(labels), "--min-observations", "2"]


def test_summary_counts_both_ends_of_an_edge(snapshot, capsys):
    assert main(["summary", *snapshot]) == 0
    result = capsys.readouterr().out
    assert "Components: 2. Largest: 2. Isolates: 1." in result
    assert "Adjacency work (V + 2E): 5" in result
    assert "Matrix positions (V x V): 9" in result


def test_unreachable_path_is_json_null(snapshot, capsys):
    assert main(["path", "a", "c", "--json", *snapshot]) == 0
    assert json.loads(capsys.readouterr().out) == {"path": None, "hops": None}


def test_lowercase_neighbor_search(snapshot, capsys):
    assert main(["neighbors", "a", "--json", *snapshot]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["ticker"] == "A"
    assert result["neighbors"][0][0] == "B"
    assert result["neighbors"][0][1] == pytest.approx(1.0)


def test_portfolio_comparison_counts_negative_pairs(snapshot, capsys):
    assert main(["compare", "--portfolio-a", "A,B", "--portfolio-b", "A,C", *snapshot]) == 0
    output = capsys.readouterr().out
    assert "Mean pairwise correlation: 1.0000" in output
    assert "Mean pairwise correlation: -1.0000" in output


def test_unknown_ticker_gives_a_readable_error(snapshot, capsys):
    assert main(["neighbors", "MISSING", *snapshot]) == 2
    assert "MISSING" in capsys.readouterr().err
