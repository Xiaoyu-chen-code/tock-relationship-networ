# Stock Relationship Network and Portfolio Diversification

## 1. What the system does

Which stocks move with a given stock? Can two stocks be connected even if their
own correlation is low? How much do the holdings of two portfolios move together?
The explorer answers these questions for a fixed sample of U.S. stocks.

Select a date range, a positive-link cutoff from 0 to 1, and a minimum number of
shared returns. The defaults use all dates, a cutoff of 0.60 and 60 observations.

- Pick a ticker to rank its direct neighbors by decreasing correlation. Ties use
  ticker order. Pick a second ticker to see a path with the fewest links. A stock
  reaches itself in zero hops. Stocks in different groups have no path.
- Pick a group to see its membership and a drawing of part or all of the group.
  A group is a maximal set of stocks connected by paths. A stock without any
  links forms its own group. The drawing limit never changes membership.
- Choose two portfolios to compare average pairwise correlation, annualized
  volatility, total return, maximum drawdown and the growth of one unit of wealth.
  The app accepts one to twelve distinct stocks per portfolio. The same stock can
  appear in both.

The methods view shows the data audit and a separately saved traversal benchmark.
The results describe the selected history. They cannot establish causation or
predict which stocks will move together next year.

## 2. Data contract

**Daily prices.** The [Yahoo Finance chart service](https://query1.finance.yahoo.com/v8/finance/chart/AAPL)
supplies a JSON array of Unix timestamps and a matching adjusted-close array per
ticker. The downloader converts each timestamp to the exchange's local date
(default America/New_York), keeps the requested half-open interval, and skips and
counts missing, nonfinite or nonpositive adjusted prices. It rejects mismatched
array lengths and missing adjusted-close arrays. Raw close and volume are kept
for inspection only. The gzipped CSV in `data/prices.csv.gz` must supply
`date` (ISO calendar date), `ticker` (nonblank symbol) and `adj_close`
(finite and positive). The loader uppercases and trims symbols, collapses
identical price observations and rejects conflicting prices for a ticker-day.

**Company labels.** The [DataHub S&P 500 list](https://github.com/datasets/s-and-p-500-companies)
is a CSV derived from Wikipedia. The downloader reads Symbol, Security and
GICS Sector, retains optional GICS Sub-Industry, and keeps the original symbol
alongside the uppercase Yahoo form (periods become hyphens). In
`data/universe.csv`, the join key is `ticker`. Names and sectors come from
`name` and `sector`. Normalized tickers must be unique. A missing name falls
back to the ticker and a missing sector to “Unknown”. A constituent can have a
shorter price history. This list captures membership at retrieval, so past
members that had left the index are missing.

**Alignment and calculations.** The snapshot has 735,215 prices, 503 tickers
and 1,484 distinct trading dates from 2021-01-04 to 2026-11-30. See
[the manifest](data/manifest.json) for request details and checksums. The panel
uses the sorted union of dates and leaves 11,237 cells empty. A simple daily
return is the adjusted price divided by the previous grid date's price, minus
one. Both prices must exist. The inclusive date filter applies to the return's
end date, so an earlier price can support the first selected return.

Each graph pair uses its shared observations. A finite Pearson correlation
strictly above the cutoff creates one undirected edge, with correlation as its
weight. Insufficient overlap or a constant series gives no edge. Portfolio
comparisons instead drop any date missing a return in either selection and
require the minimum number of complete dates. They average every distinct
within-portfolio pair once, including negative and weak correlations. One stock
or any undefined pair gives an undefined mean. Daily returns are equally
weighted and rebalanced daily, without costs. Volatility is the sample standard
deviation times √252. Total return compounds those daily returns. Drawdown
measures the worst relative fall from the running wealth peak, starting at one.

## 3. Data structure and algorithm decision

`StockNetwork` stores a dictionary of neighbors for each ticker. Each link is
stored in both directions. A FIFO queue performs breadth-first search (BFS).
Marking each ticker when it enters the queue preserves its first predecessor.
Since BFS visits successive hop counts in order, following those predecessors
gives a minimum-hop path. Weights rank neighbors. They are not path distances.

The alternative, `MatrixNetwork`, scans one full correlation row per visited
stock. It implements connected components independently. Timings compare that
operation only. Matrix costs for neighbors and paths below describe how a
row-scanning implementation would behave.

Let V be the number of tickers, E the number of undirected links, d one ticker's
degree, T the number of dates and k the number of distinct selected holdings
across two portfolios. Costs assume expected constant-time dictionary operations.

| Operation | Adjacency lists | Matrix scan |
| --- | --- | --- |
| Compute returns from an aligned panel | O(TV) | O(TV) |
| Compute all pair correlations | O(TV²) | O(TV²) |
| Validate and build from correlations | O(V²) | O(V²) |
| Rank direct neighbors | O(1 + d log(d + 1)) | O(V + d log(d + 1)) |
| Find all components before sorting | O(V + E) | O(V²) |
| Sort component output for display | O(V log V) | O(V log V) |
| Find one minimum-hop path, worst case | O(V + E) | O(V²) |
| Validate returns, align dates and compare holdings | O(TV + T log T + Tk²) | O(TV + T log T + Tk²) |

With 503 stocks at 0.60, the [benchmark](reports/benchmark.csv) finds 1,469
links and 205 groups. The list traversal covers 503 vertices plus 2,938
neighbor entries. The matrix loop considers 253,009 positions, skipping the
diagonal and visited tickers before checking values. The saved runs include
output sorting and separate construction from traversal. Lists help repeated
queries on this sparse graph. For a dense graph the advantage shrinks, and
building the lists costs extra time. Lists alone occupy O(V + E) space. This
app also keeps the O(V²) correlation matrix.

## 4. Falsification

If the only simple paths from A to T are A–B–T and A–Z–Y–X–T, returning anything other than A–B–T falsifies the minimum-hop claim.
