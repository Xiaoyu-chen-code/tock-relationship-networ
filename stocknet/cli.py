"""Command-line access to the same analyses used by the Streamlit app."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .data import DataValidationError, PriceDataset, correlation_matrix
from .graph import StockNetwork
from .portfolio import compare_portfolios

ROOT = Path(__file__).resolve().parents[1]


def _symbols(value: str) -> list[str]:
    return [symbol.strip().upper() for symbol in value.split(",") if symbol.strip()]


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Explore historical stock relationships.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in [
        ("summary", "Show the loaded data and graph summary"),
        ("neighbors", "List a stock's strongest direct connections"),
        ("components", "Find groups connected by above-threshold edges"),
        ("path", "Find a minimum-hop relationship path"),
        ("compare", "Compare two equal-weight portfolios on identical dates"),
    ]:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("--data", type=Path, default=ROOT / "data/prices.csv.gz")
        sub.add_argument("--metadata", type=Path, default=ROOT / "data/universe.csv")
        sub.add_argument("--start", help="First return date, inclusive")
        sub.add_argument("--end", help="Last return date, inclusive")
        sub.add_argument("--min-observations", type=int, default=60)
        sub.add_argument("--threshold", type=float, default=0.6)
        sub.add_argument("--json", action="store_true", help="Machine-readable output")
        if name == "neighbors":
            sub.add_argument("ticker")
            sub.add_argument("--limit", type=int, default=10)
        elif name == "components":
            sub.add_argument("--limit", type=int, default=10)
        elif name == "path":
            sub.add_argument("source")
            sub.add_argument("target")
        elif name == "compare":
            sub.add_argument("--portfolio-a", default="AAPL,MSFT,NVDA,GOOGL")
            sub.add_argument("--portfolio-b", default="AAPL,JPM,XOM,JNJ")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        dataset = PriceDataset.from_csv(args.data, args.metadata)
        returns = dataset.daily_returns(start=args.start, end=args.end)
        if returns.empty:
            raise DataValidationError("No observations fall within the selected dates.")
        if args.command == "compare":
            metrics = compare_portfolios(returns, {
                "Portfolio A": _symbols(args.portfolio_a),
                "Portfolio B": _symbols(args.portfolio_b),
            }, min_observations=args.min_observations)
            payload = {name: asdict(result) for name, result in metrics.items()}
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                for name, metric in metrics.items():
                    average = "undefined" if metric.mean_correlation is None else f"{metric.mean_correlation:.4f}"
                    print(f"{name}: {', '.join(metric.tickers)}")
                    print(f"  Shared return dates: {metric.n_observations:,} ({metric.start} to {metric.end})")
                    print(f"  Mean pairwise correlation: {average}")
                    print(f"  Annualized volatility: {metric.annualized_volatility:.2%}")
                    print(f"  Cumulative return: {metric.cumulative_return:.2%}")
                    print(f"  Maximum drawdown: {metric.max_drawdown:.2%}")
                print("Historical daily rebalancing, equal weights, no costs; not a forecast.")
            return 0
        network = StockNetwork(correlation_matrix(returns, args.min_observations), args.threshold)
        if args.command == "summary":
            groups = network.components()
            payload = dict(dataset.audit)
            payload.update({"return_dates": len(returns), "threshold": network.threshold,
                            "edges": network.edge_count, "components": len(groups),
                            "largest_component": len(groups[0]) if groups else 0,
                            "isolates": sum(not adjacent for adjacent in network.adjacency.values())})
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                print(f"Loaded {dataset.audit['price_records']:,} adjusted price records for {len(dataset.tickers)} tickers.")
                print(f"Price dates: {dataset.audit['date_start']} to {dataset.audit['date_end']}")
                print(f"Trading dates: {dataset.audit['trading_dates']:,}; missing price cells: {dataset.audit['missing_price_cells']:,}")
                print(f"Graph: {len(network.nodes)} nodes, {network.edge_count:,} edges (correlation > {network.threshold:.2f}).")
                print(f"Components: {len(groups)}. Largest: {payload['largest_component']}. Isolates: {payload['isolates']}.")
                # Count iterations in the two traversal loops, independent of hardware.
                vertices = len(network.nodes)
                print(f"Adjacency work (V + 2E): {vertices + 2 * network.edge_count:,}")
                print(f"Matrix positions (V x V): {vertices * vertices:,}")
        elif args.command == "neighbors":
            ticker = args.ticker.strip().upper()
            neighbors = network.neighbors(ticker, args.limit)
            if args.json:
                print(json.dumps({"ticker": ticker, "neighbors": neighbors}, indent=2))
            else:
                print(f"Direct neighbors of {ticker}, correlation > {network.threshold:.2f}")
                for neighbor, weight in neighbors:
                    company = dataset.metadata.loc[neighbor]
                    print(f"{neighbor:6} {weight:.4f}  {company['name']} ({company['sector']})")
                if not neighbors:
                    print("No qualifying neighbors in this window.")
        elif args.command == "components":
            if args.limit < 1:
                raise DataValidationError("The component display limit must be positive.")
            groups = network.components()
            if args.json:
                print(json.dumps({"total": len(groups), "components": groups[:args.limit]}, indent=2))
            else:
                print(f"{len(groups)} connected groups; showing up to {args.limit}.")
                for index, group in enumerate(groups[:args.limit], start=1):
                    print(f"{index:2}. {len(group):3} stocks: {', '.join(group)}")
                print("Connections can be indirect; not every pair in a group exceeds the threshold.")
        elif args.command == "path":
            path = network.shortest_path(args.source.strip().upper(), args.target.strip().upper())
            if args.json:
                print(json.dumps({"path": path, "hops": len(path) - 1 if path else None}))
            else:
                print(" -> ".join(path) if path else "No connection at this threshold.")
                if path:
                    print(f"{len(path) - 1} hops. Edge weights describe correlations, not distances.")
        return 0
    except (DataValidationError, KeyError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
