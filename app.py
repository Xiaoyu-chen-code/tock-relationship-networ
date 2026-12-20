"""Run with ``streamlit run app.py`` from the repository root."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from stocknet.data import DataValidationError, PriceDataset, correlation_matrix
from stocknet.graph import StockNetwork
from stocknet.portfolio import compare_portfolios
from stocknet.viz import correlation_figure, line_figure, network_figure


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
PLOT_CONFIG = {"displaylogo": False, "responsive": True}


@st.cache_data(show_spinner="Reading the saved price data…")
def load_snapshot(
    price_path: str,
    metadata_path: str | None,
    price_version: int,
    metadata_version: int,
) -> PriceDataset:
    """Include file modification times in the cache key after a data refresh."""
    return PriceDataset.from_csv(price_path, metadata_path=metadata_path)


@st.cache_data(show_spinner=False)
def calculate_correlations(returns: pd.DataFrame, minimum: int) -> pd.DataFrame:
    """Cache by both the selected return window and the overlap requirement."""
    return correlation_matrix(returns, min_observations=minimum)


def metadata_value(dataset: PriceDataset, ticker: str, field: str) -> str:
    metadata = dataset.metadata
    if ticker in metadata.index and field in metadata.columns:
        value = metadata.loc[ticker, field]
        if pd.notna(value):
            return str(value)
    return ticker if field == "name" else "Not provided"


def company_label(dataset: PriceDataset, ticker: str) -> str:
    name = metadata_value(dataset, ticker, "name")
    return ticker if name == ticker else f"{ticker} — {name}"


def load_manifest() -> dict:
    path = DATA / "manifest.json"
    if not path.exists():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, ValueError):
        return {}


def csv_bytes(frame: pd.DataFrame, *, index: bool = False) -> bytes:
    return frame.to_csv(index=index).encode("utf-8")


def render_explorer(
    dataset: PriceDataset,
    returns: pd.DataFrame,
    network: StockNetwork,
    start: str,
    end: str,
) -> None:
    left, right = st.columns([3, 1])
    symbols = list(network.nodes)
    with left:
        selected = st.selectbox(
            "Choose a stock",
            symbols,
            index=symbols.index("JPM") if "JPM" in symbols else 0,
            format_func=lambda ticker: company_label(dataset, ticker),
            key="explorer_ticker",
        )
    with right:
        limit = st.selectbox("Neighbors to show", [5, 10, 20], index=1)
    neighbors = network.neighbors(selected)
    st.caption(
        f"{metadata_value(dataset, selected, 'sector')} · "
        f"{int(returns[selected].notna().sum()):,} available daily returns · "
        f"{len(neighbors)} links above {network.threshold:.2f}"
    )

    table_col, chart_col = st.columns([1.15, 1.85], gap="large")
    with table_col:
        st.subheader("Strongest neighbors")
        if not neighbors:
            st.info(
                "This stock has no links at the current settings. Try a lower "
                "threshold or a longer date window."
            )
        else:
            rows = [
                {
                    "Ticker": ticker,
                    "Correlation": weight,
                    "Shared days": int(returns[[selected, ticker]].notna().all(axis=1).sum()),
                    "Sector": metadata_value(dataset, ticker, "sector"),
                }
                for ticker, weight in neighbors[:limit]
            ]
            neighbor_frame = pd.DataFrame(rows)
            st.dataframe(
                neighbor_frame,
                hide_index=True,
                width="stretch",
                column_config={
                    "Correlation": st.column_config.NumberColumn(format="%.3f"),
                    "Shared days": st.column_config.NumberColumn(format="%d"),
                },
            )
            st.download_button(
                "Download neighbor table",
                csv_bytes(neighbor_frame),
                file_name=f"{selected}_neighbors.csv",
                mime="text/csv",
            )
        st.caption("Links are based on daily returns, not on the levels of stock prices.")
    with chart_col:
        st.subheader("Price history")
        chart_tickers = [selected] + [ticker for ticker, _ in neighbors[:3]]
        prices = dataset.prices.loc[start:end, chart_tickers]
        shared = prices.dropna(how="any")
        if shared.empty:
            st.info("There are no shared price dates for these stocks in this window.")
        else:
            first_day = shared.index[0]
            indexed = prices.loc[first_day:].divide(prices.loc[first_day]).multiply(100)
            st.plotly_chart(
                line_figure(indexed, y_title="Adjusted price index"),
                width="stretch",
                config=PLOT_CONFIG,
                key="price_history",
            )
            st.caption(
                f"Selected stock and up to three neighbors, rebased to 100 on "
                f"{first_day:%Y-%m-%d}. Missing prices remain gaps."
            )

    with st.expander("Find an indirect connection"):
        destination = st.selectbox(
            "Connect the selected stock to",
            symbols,
            index=symbols.index("BAC") if "BAC" in symbols else min(1, len(symbols) - 1),
            format_func=lambda ticker: company_label(dataset, ticker),
            key="path_destination",
        )
        path = network.shortest_path(selected, destination)
        if path is None:
            st.info("These stocks are in different connected groups at the current threshold.")
        elif len(path) == 1:
            st.write("The start and destination are the same stock: zero hops.")
        else:
            st.write(" → ".join(path))
            st.caption(
                f"{len(path) - 1} hops. Breadth-first search finds a path with the fewest "
                "links; it does not maximize correlation along the path."
            )
            st.dataframe(
                pd.DataFrame(
                    [{"From": a, "To": b, "Correlation": network.adjacency[a][b]}
                     for a, b in zip(path, path[1:])]
                ),
                hide_index=True,
                width="stretch",
                column_config={"Correlation": st.column_config.NumberColumn(format="%.3f")},
            )


def render_groups(dataset: PriceDataset, network: StockNetwork) -> None:
    components = network.components()
    isolates = sum(len(component) == 1 for component in components)
    first, second, third = st.columns(3)
    first.metric("Connected groups", len(components))
    second.metric("Largest group", len(components[0]) if components else 0)
    third.metric("Isolated stocks", isolates)
    st.caption(
        "A group includes stocks linked directly or through other stocks. "
        "Two stocks in the same group can still have a low pairwise correlation."
    )
    group_col, nodes_col = st.columns([3, 1])
    with group_col:
        index = st.selectbox(
            "Choose a connected group",
            range(len(components)),
            format_func=lambda i: (
                f"Group {i + 1} — {len(components[i])} stock"
                f"{'s' if len(components[i]) != 1 else ''} "
                f"({', '.join(components[i][:4])}{', …' if len(components[i]) > 4 else ''})"
            ),
        )
    with nodes_col:
        maximum = st.selectbox("Drawing limit", [20, 40, 60], index=1)
    component = components[index]
    chosen = sorted(component, key=lambda ticker: (-len(network.adjacency[ticker]), ticker))[:maximum]
    chart_col, table_col = st.columns([1.8, 1.2], gap="large")
    with chart_col:
        figure, displayed_edges, induced_edges = network_figure(network, chosen, dataset.metadata)
        st.plotly_chart(figure, width="stretch", config=PLOT_CONFIG, key="component_network")
        st.caption(
            f"Drawing {len(chosen)} of {len(component)} stocks and {displayed_edges} of "
            f"{induced_edges} links among the drawn stocks. Larger groups show their "
            "highest-degree stocks; dense drawings show the strongest 400 links. "
            "Node positions are a circular layout, not statistical distances."
        )
    with table_col:
        st.subheader("All group members")
        members = pd.DataFrame(
            [{"Ticker": ticker,
              "Name": metadata_value(dataset, ticker, "name"),
              "Sector": metadata_value(dataset, ticker, "sector"),
              "Links": len(network.adjacency[ticker])}
             for ticker in sorted(component, key=lambda t: (-len(network.adjacency[t]), t))]
        )
        st.dataframe(members, hide_index=True, width="stretch", height=380)
        st.download_button(
            "Download full group",
            csv_bytes(members),
            file_name=f"connected_group_{index + 1}.csv",
            mime="text/csv",
        )


def default_portfolios(symbols: list[str]) -> tuple[list[str], list[str]]:
    """Use recognizable examples when present, with a safe small-universe fallback."""
    available = set(symbols)
    first = [ticker for ticker in ["AAPL", "MSFT", "NVDA", "GOOGL"] if ticker in available]
    second = [ticker for ticker in ["AAPL", "JPM", "XOM", "JNJ"] if ticker in available]
    if len(first) < 2:
        first = symbols[:min(4, len(symbols))]
    if len(second) < 2:
        second = symbols[-min(4, len(symbols)):]
    return first, second


def render_portfolios(dataset: PriceDataset, returns: pd.DataFrame, minimum: int) -> None:
    symbols = list(dataset.tickers)
    default_a, default_b = default_portfolios(symbols)
    left, right = st.columns(2)
    with left:
        portfolio_a = st.multiselect("Portfolio A", symbols, default=default_a, max_selections=12)
    with right:
        portfolio_b = st.multiselect("Portfolio B", symbols, default=default_b, max_selections=12)
    st.caption(
        "Each portfolio uses equal weights, rebalanced daily. Both are evaluated "
        "on the same dates with complete returns for every selected stock. "
        "Every pair counts toward the mean, even when it has no graph link."
    )
    if not portfolio_a or not portfolio_b:
        st.info("Choose at least one stock in each portfolio to see the comparison.")
        return
    selections = {"Portfolio A": portfolio_a, "Portfolio B": portfolio_b}
    try:
        results = compare_portfolios(returns, selections, min_observations=minimum)
    except (ValueError, KeyError) as error:
        st.warning(str(error))
        return

    rows = []
    for name, values in results.items():
        rows.append({
            "Portfolio": name,
            "Stocks": len(values.tickers),
            "Mean correlation": values.mean_correlation,
            "Annualized volatility": values.annualized_volatility * 100,
            "Period return": values.cumulative_return * 100,
            "Maximum drawdown": values.max_drawdown * 100,
        })
    summary = pd.DataFrame(rows)
    st.dataframe(
        summary,
        hide_index=True,
        width="stretch",
        column_config={
            "Mean correlation": st.column_config.NumberColumn(format="%.3f", help="Average over distinct stock pairs; undefined for one stock."),
            "Annualized volatility": st.column_config.NumberColumn(format="%.2f%%", help="Sample standard deviation of portfolio daily returns × √252."),
            "Period return": st.column_config.NumberColumn(format="%.2f%%"),
            "Maximum drawdown": st.column_config.NumberColumn(format="%.2f%%", help="Worst fall from the running peak, including the initial wealth of 1."),
        },
    )
    reference = next(iter(results.values()))
    st.caption(
        f"{reference.n_observations:,} shared return observations, {reference.start} to "
        f"{reference.end}. Returns on other dates are excluded from both portfolios."
    )
    union = sorted(set(portfolio_a) | set(portfolio_b))
    aligned = returns.loc[:, union].dropna(how="any")
    daily = pd.DataFrame({name: aligned[tickers].mean(axis=1) for name, tickers in selections.items()})
    wealth = (1 + daily).cumprod()
    initial_date = wealth.index[0] - pd.Timedelta(days=1)
    wealth = pd.concat([pd.DataFrame(1.0, index=[initial_date], columns=wealth.columns), wealth])
    st.subheader("Historical portfolio paths")
    st.plotly_chart(line_figure(wealth, y_title="Growth of 1", height=360), width="stretch", config=PLOT_CONFIG, key="portfolio_wealth")
    st.caption(
        "Starting wealth is 1 before the first included return. These paths omit trading "
        "costs and taxes. Lower historical correlation alone does not guarantee lower "
        "portfolio risk or future diversification."
    )
    st.download_button("Download comparison", csv_bytes(summary), file_name="portfolio_comparison.csv", mime="text/csv")
    with st.expander("Inspect all selected stock correlations"):
        st.plotly_chart(correlation_figure(aligned.corr()), width="stretch", config=PLOT_CONFIG, key="portfolio_correlation")
        st.caption("This uses the full signed correlations. The graph threshold does not change portfolio statistics.")


def render_methods(dataset: PriceDataset, returns: pd.DataFrame, minimum: int, manifest: dict) -> None:
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Snapshot and data checks")
        st.write(
            f"The saved snapshot contains **{int(dataset.prices.notna().sum().sum()):,} price records** "
            f"for **{len(dataset.tickers)} stocks**, from **{dataset.prices.index.min():%Y-%m-%d}** "
            f"to **{dataset.prices.index.max():%Y-%m-%d}**."
        )
        source = manifest.get("source", "See data/README.md")
        if isinstance(source, dict):
            source = source.get("name", json.dumps(source))
        retrieved = manifest.get("retrieved_at_utc", "Not recorded")
        st.caption(f"Source: {source}. Retrieved: {retrieved}.")
        observations = returns.notna().sum()
        insufficient = int((observations < minimum).sum())
        stock_label = "stock has" if insufficient == 1 else "stocks have"
        st.write(
            f"In the selected window, **{insufficient} {stock_label}** "
            f"fewer than {minimum} usable returns. A pair also needs {minimum} overlapping "
            "dates to receive a correlation."
        )
        st.caption("The app reads local data and does not fetch live prices when you change a setting.")
        with st.expander("Data provenance"):
            if manifest:
                st.json(manifest)
            else:
                st.write("No manifest is present. See data/README.md for the snapshot's source.")
        with st.expander("Loader audit"):
            st.json(json.loads(json.dumps(dataset.audit, default=str)))
        health = pd.DataFrame({"Ticker": observations.index, "Usable returns": observations.values})
        health["Name"] = [metadata_value(dataset, ticker, "name") for ticker in health["Ticker"]]
        health = health.sort_values(["Usable returns", "Ticker"], ascending=[True, True])
        st.dataframe(health, hide_index=True, width="stretch", height=260)
    with right:
        st.subheader("How to read the results")
        st.markdown(
            "**Returns.** Daily simple returns are computed from adjusted prices. "
            "Missing prices are not filled, and a missing price also prevents a return "
            "for the following observation.\n\n"
            "**Links.** A link exists when the Pearson correlation is strictly greater "
            "than the selected threshold. Negative correlations are retained in the "
            "full matrix, but are not links in this positive-correlation network.\n\n"
            "**Groups.** Breadth-first search identifies connected components. Every "
            "stock in a component is reachable from every other; not every pair is "
            "necessarily strongly correlated.\n\n"
            "**Portfolios.** Comparisons use the same complete return dates across "
            "all selected stocks. The mean correlation excludes self-correlations. "
            "A one-stock portfolio has no pairwise correlation to average.\n\n"
            "**Scope.** These are historical relationships in the selected stock "
            "universe. They are not forecasts or causal relationships. The fixed "
            "stock universe does not reconstruct historical index membership."
        )
    st.subheader("Adjacency lists versus a matrix")
    st.write(
        "Both representations can find the same connected components. Adjacency-list "
        "traversal visits the stored links in O(V + E), while a matrix implementation "
        "scans V entries for each visited stock, taking O(V²). Computing all "
        "correlations is still required; the graph does not eliminate that cost."
    )
    candidates = [ROOT / "reports" / filename for filename in ["benchmark.csv", "benchmarks.csv", "benchmark_results.csv"]]
    benchmark_path = next((path for path in candidates if path.exists()), None)
    if benchmark_path:
        try:
            benchmark = pd.read_csv(benchmark_path)
            plot_columns = {"n_stocks", "adjacency_median_ms", "matrix_median_ms"}
            plotted = benchmark
            if plot_columns.issubset(benchmark.columns):
                if "threshold" in benchmark.columns:
                    thresholds = sorted(benchmark["threshold"].dropna().unique())
                    if thresholds:
                        selected_threshold = st.selectbox(
                            "Benchmark link threshold", thresholds,
                            index=thresholds.index(0.60) if 0.60 in thresholds else 0,
                            format_func=lambda value: f"ρ > {value:.2f}",
                        )
                        plotted = benchmark.loc[benchmark["threshold"] == selected_threshold]
                # Report the amount of work separately from machine-dependent timings.
                if {"n_edges", "adjacency_visits_budget", "matrix_cells_budget"}.issubset(plotted.columns):
                    row = plotted.loc[plotted["n_stocks"].idxmax()]
                    count, visits, cells = st.columns(3)
                    count.metric("Stocks in largest run", f"{int(row['n_stocks']):,}")
                    visits.metric("List entries + vertices", f"{int(row['adjacency_visits_budget']):,}")
                    cells.metric("Matrix positions", f"{int(row['matrix_cells_budget']):,}")
                    st.caption(
                        f"With {int(row['n_edges']):,} undirected links, each edge appears twice. "
                        "The list traversal visits V + 2E entries including the vertices. "
                        "The matrix loop scans V × V positions. These counts exclude sorting."
                    )
                timing = plotted.sort_values("n_stocks").set_index("n_stocks")
                timing = timing[["adjacency_median_ms", "matrix_median_ms"]].rename(
                    columns={"adjacency_median_ms": "Adjacency-list BFS", "matrix_median_ms": "Matrix BFS"}
                )
                figure = line_figure(timing, y_title="Median traversal time (ms)", height=300)
                figure.update_xaxes(title_text="Number of stocks")
                st.plotly_chart(figure, width="stretch", config=PLOT_CONFIG, key="benchmark_timings")
            st.dataframe(plotted, hide_index=True, width="stretch")
            st.caption(
                "Saved benchmark results. Traversal timings exclude correlation computation "
                "and representation construction; both include sorting the output. "
                "See the benchmark report for the environment and construction costs."
            )
        except (OSError, ValueError):
            st.info("The benchmark file could not be read. The data exploration features are still available.")
    else:
        st.caption("Run the repository's benchmark script to record the measured comparison.")


def main() -> None:
    st.set_page_config(page_title="Stock Relationship Network", page_icon="📈", layout="wide")
    st.markdown(
        "<style>.block-container{padding-top:4rem;max-width:1450px}"
        "[data-testid='stMetricValue']{font-size:1.75rem}"
        "[data-testid='stSidebar']{background:#f5f7fa}"
        ".stTabs [data-baseweb='tab']{font-size:1rem}</style>",
        unsafe_allow_html=True,
    )
    st.caption("SI 507 CAPSTONE")
    st.title("Stock Relationship Network")
    st.write("Explore how stocks moved together, then compare the diversification of your own stock selections.")

    prices = DATA / "prices.csv.gz"
    if not prices.exists():
        prices = DATA / "prices.csv"
    if not prices.exists():
        st.error("The price snapshot is missing. Follow the data-download step in README.md, then restart the app.")
        return
    metadata = DATA / "universe.csv"
    try:
        dataset = load_snapshot(
            str(prices), str(metadata) if metadata.exists() else None,
            prices.stat().st_mtime_ns, metadata.stat().st_mtime_ns if metadata.exists() else 0,
        )
    except (DataValidationError, OSError, ValueError) as error:
        st.error(f"Could not load the price snapshot: {error}")
        return
    if dataset.prices.empty or not dataset.tickers:
        st.error("The snapshot contains no usable prices.")
        return
    manifest = load_manifest()
    with st.sidebar:
        st.header("View settings")
        earliest = dataset.prices.index.min().date()
        latest = dataset.prices.index.max().date()
        chosen_dates = st.date_input("Date window", value=(earliest, latest), min_value=earliest, max_value=latest)
        threshold = st.slider("Link threshold", min_value=0.0, max_value=1.0, value=0.60, step=0.01, help="A link requires a positive correlation strictly above this value.")
        minimum = int(st.number_input("Minimum overlapping returns", min_value=2, max_value=10000, value=60, step=1, help="Applies to each correlation pair and to common-date portfolio comparisons."))
        st.caption(f"A link requires ρ > {threshold:.2f}. No absolute-correlation filter is used.")
        st.divider()
        st.caption(f"Saved data through {latest:%Y-%m-%d}")
        st.caption("Change the date window to explore how the relationships differ across periods.")
    if not isinstance(chosen_dates, (tuple, list)) or len(chosen_dates) != 2:
        st.info("Select both a start and an end date in the sidebar.")
        return
    start, end = (value.isoformat() for value in chosen_dates)
    try:
        returns = dataset.daily_returns(start=start, end=end)
        if returns.empty:
            st.info("There are no observations in this date window. Select a wider range.")
            return
        correlations = calculate_correlations(returns, minimum)
        network = StockNetwork(correlations, threshold=threshold)
    except (ValueError, KeyError) as error:
        st.error(str(error))
        return

    first, second, third, fourth = st.columns(4)
    first.metric("Stocks", len(network.nodes))
    second.metric("Dates in window", len(returns))
    third.metric("Network links", f"{network.edge_count:,}")
    fourth.metric("Threshold", f"> {threshold:.2f}")
    st.caption(f"Selected window: {start} to {end}. The link threshold affects the graph only. Timings use the saved benchmark.")
    tabs = st.tabs(["Explore a stock", "Connected groups", "Compare portfolios", "Data & methods"])
    with tabs[0]:
        render_explorer(dataset, returns, network, start, end)
    with tabs[1]:
        render_groups(dataset, network)
    with tabs[2]:
        render_portfolios(dataset, returns, minimum)
    with tabs[3]:
        render_methods(dataset, returns, minimum, manifest)


if __name__ == "__main__":
    main()
