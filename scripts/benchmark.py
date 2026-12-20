"""Benchmark two graph representations using the bundled real price snapshot.

Both representations are constructed before traversal is timed. Data loading,
return calculation, correlations, and construction are reported separately.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter_ns

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stocknet import MatrixNetwork, PriceDataset, StockNetwork, correlation_matrix


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def timed(function):
    before = perf_counter_ns()
    result = function()
    return result, (perf_counter_ns() - before) / 1_000_000


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, default=ROOT / "data/prices.csv.gz")
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/universe.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "reports")
    parser.add_argument("--sizes", default="50,100,200,400,all")
    parser.add_argument("--thresholds", default="0.3,0.6,0.8")
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--min-observations", type=int, default=60)
    parser.add_argument("--seed", type=int, default=507)
    args = parser.parse_args(argv)
    if args.repeats < 3:
        parser.error("Use at least three timed repetitions.")
    if not args.prices.is_file():
        parser.error(f"Price snapshot not found: {args.prices}. Run scripts/download_data.py first.")
    try:
        thresholds = sorted(set(float(value) for value in args.thresholds.split(",")))
        requested = [value.strip() for value in args.sizes.split(",")]
        if not thresholds or any(not np.isfinite(value) or not 0 <= value <= 1 for value in thresholds):
            raise ValueError("Thresholds must be finite and lie in [0, 1].")
        if any(value != "all" and int(value) < 1 for value in requested):
            raise ValueError("Stock counts must be positive.")
    except ValueError as exc:
        parser.error(str(exc))

    metadata = args.metadata if args.metadata.is_file() else None
    dataset, load_ms = timed(lambda: PriceDataset.from_csv(args.prices, metadata))
    returns, returns_ms = timed(dataset.daily_returns)
    correlations, correlation_ms = timed(
        lambda: correlation_matrix(returns, min_observations=args.min_observations)
    )
    universe = list(correlations.columns)
    if not universe:
        parser.error("The snapshot has no stock columns.")
    sizes = sorted({len(universe) if value == "all" else int(value)
                    for value in requested
                    if value == "all" or int(value) <= len(universe)})
    if not sizes:
        parser.error("Every requested size exceeds the dataset; include 'all'.")
    # A seeded ordering gives nested subsets without taking only the first
    # alphabetical companies. Each subset is sorted for reproducible output.
    ordering = np.random.default_rng(args.seed).permutation(universe).tolist()
    selections = {str(size): sorted(ordering[:size]) for size in sizes}
    rows = []
    print(f"Loaded {dataset.audit['price_records']:,} real price records; "
          f"{len(universe)} tickers; {len(returns)} return-grid rows.", flush=True)

    for size in sizes:
        tickers = selections[str(size)]
        matrix = correlations.loc[tickers, tickers]
        for threshold in thresholds:
            adjacency, adjacency_build_ms = timed(lambda: StockNetwork(matrix, threshold))
            baseline, matrix_build_ms = timed(lambda: MatrixNetwork(matrix, threshold))
            expected = adjacency.components()
            assert baseline.components() == expected, "Representations disagree during warm-up."
            timings = {"adjacency": [], "matrix": []}
            methods = {"adjacency": adjacency.components, "matrix": baseline.components}
            for repeat in range(args.repeats):
                order = ("adjacency", "matrix") if repeat % 2 == 0 else ("matrix", "adjacency")
                for name in order:
                    result, elapsed = timed(methods[name])
                    assert result == expected, f"{name} changed its component result."
                    timings[name].append(elapsed)
            adjacency_ms = statistics.median(timings["adjacency"])
            matrix_ms = statistics.median(timings["matrix"])
            edges = adjacency.edge_count
            rows.append({
                "n_stocks": size,
                "threshold": threshold,
                "n_edges": edges,
                "n_components": len(expected),
                "density": 2 * edges / (size * (size - 1)) if size > 1 else 0.0,
                "adjacency_build_ms": adjacency_build_ms,
                "matrix_build_ms": matrix_build_ms,
                "adjacency_median_ms": adjacency_ms,
                "matrix_median_ms": matrix_ms,
                "speedup": matrix_ms / adjacency_ms if adjacency_ms else None,
                "adjacency_visits_budget": size + 2 * edges,
                "matrix_cells_budget": size * size,
                "repeats": args.repeats,
                "results_equal": True,
            })
            print(f"V={size:3d}, threshold={threshold:.1f}, E={edges:6d}: "
                  f"adjacency={adjacency_ms:.3f} ms, matrix={matrix_ms:.3f} ms", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "benchmark.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    environment = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor() or "not reported",
        "versions": {"numpy": np.__version__, "pandas": pd.__version__},
        "thread_environment": {name: os.environ.get(name) for name in
                               ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]},
        "data": {
            "price_file": args.prices.name,
            "price_file_sha256": digest(args.prices),
            "metadata_file": metadata.name if metadata else None,
            "metadata_file_sha256": digest(metadata) if metadata else None,
            "audit": dataset.audit,
            "return_grid_rows": len(returns),
            "finite_return_observations": int(returns.notna().sum().sum()),
            "correlation_matrix_size": list(correlations.shape),
            "min_pair_observations": args.min_observations,
        },
        "preprocessing_ms": {
            "load_and_validate": load_ms,
            "daily_returns": returns_ms,
            "full_correlation_matrix": correlation_ms,
        },
        "method": {
            "timer": "time.perf_counter_ns",
            "repetitions_per_method": args.repeats,
            "aggregation": "median",
            "warmups_per_method": 1,
            "call_order": "alternates adjacency-first and matrix-first",
            "construction": "one separately timed construction per representation, size, and threshold",
            "timed_work": "components() on prebuilt objects, including identical canonical output sorting",
            "excluded_from_traversal": "data loading, returns, correlations, validation, and graph construction",
            "operation_budget_note": "V+2E and V^2 describe traversal work only; they exclude output sorting and setup",
            "memory_note": "Both implementations retain the full correlation matrix; this is not an end-to-end O(V+E) memory claim",
            "limitations": "Single-host measurements; medians are observations, not guaranteed speedups on other machines",
        },
        "sample_selection": {"seed": args.seed, "nested_subsets": True, "tickers_by_size": selections},
        "thresholds": thresholds,
        "actual_sizes": sizes,
        "all_results_equal": all(row["results_equal"] for row in rows),
        "source_sha256": {
            "scripts/benchmark.py": digest(Path(__file__)),
            "stocknet/data.py": digest(ROOT / "stocknet/data.py"),
            "stocknet/graph.py": digest(ROOT / "stocknet/graph.py"),
        },
    }
    (args.output / "benchmark_environment.json").write_text(
        json.dumps(environment, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(rows)} benchmark rows to {args.output / 'benchmark.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
