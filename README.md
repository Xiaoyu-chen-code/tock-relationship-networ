# Stock Relationship Network and Portfolio Diversification

**Xiaoyu Chen · SI 507 Capstone · Fall 2026**

Do two stocks need a high correlation to belong to the same group? In the
saved sample, A and CRL fall just below 0.60, yet each has a strong link
to IQV. The app lets you investigate that distinction and compare portfolios
on identical trading dates.

[Specification](SPEC.md) · [Data sources](data/README.md) · [Findings](reports/analysis.md) · [AI use](AI_LOG.md)

## Run from a fresh clone

Open a terminal at the repository root, where `app.py` is located. Use
**CPython 3.12**. On macOS or Linux, run these commands in order.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/verify_snapshot.py
python -m pytest -q
python -m streamlit run app.py
```

On Windows PowerShell, replace the first two lines with the following.
Then run the same four commands starting with `python -m pip install`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Data comes with the clone.** Leave `data/prices.csv.gz` compressed. The
verification command checks file hashes and loads the 735,215 observations,
503 tickers and 1,484 trading dates. No API key, live data service or manual
download is needed after installing dependencies. A successful test run
reports 72 passing cases. Open the Local URL Streamlit prints, normally
[localhost:8501](http://localhost:8501). Stop the server with Ctrl+C.

## Three things to try

Keep the full sample, a minimum of 60 shared returns and the initial 0.60
threshold to reproduce these examples.

1. **Explore a stock.** Choose JPM and display five neighbors. BAC is first
   at roughly 0.810. For an indirect path, choose A, expand **Find an
   indirect connection** and select CRL. The two links go through IQV.
2. **Connected groups.** The initial graph has 1,469 edges and 205 groups.
   Change the drawing limit to 20. Membership stays the same. Raising the
   link threshold to 0.80 leaves 142 edges and 423 groups. Reset it to 0.60.
3. **Compare portfolios.** The two defaults share 1,483 daily returns.
   Their mean pairwise correlations are about 0.512 and 0.206. Expand
   **Inspect all selected stock correlations** to see the pairs. Changing
   holdings can change the shared dates. Changing the graph cutoff cannot.

In **Data & methods**, scroll to the saved benchmark and choose 0.60. For
503 stocks the list traversal visits 3,441 vertices and neighbor entries
combined. The matrix loop scans 253,009 positions. Construction costs and
traversal times are reported separately. [Measured results](reports/benchmark.csv)
and [run details](reports/benchmark_environment.json) cover 15 cases.

## Terminal interface

These commands work in the same environment with the server stopped.

```bash
python -m stocknet neighbors JPM --limit 5
python -m stocknet summary
python -m stocknet summary --threshold 0.80
python -m stocknet path A CRL
python -m stocknet compare
```

Use `python -m stocknet compare --help` to change the two portfolios. For
example, `python -m stocknet compare --portfolio-a AAPL,MSFT --portfolio-b JPM,XOM`
uses the dates common to all four stocks.

## Check the minimum-hop claim

The [test](tests/test_graph.py) gives BFS a two-hop route and a four-hop
detour. A stack can take the detour first. Run the specific check with

```bash
python -m pytest -q -k lifo_detour
```

The [mutation experiment](reports/mutation_results.md) temporarily replaces
the queue with a stack in a separate copy and checks that pytest catches
it. Other tests cover missing prices, threshold equality, grouping against
an independent union-find implementation, portfolio arithmetic and CLI errors.

## Optional reproduction

To regenerate the benchmark, interface checks, mutation experiment and
analysis in `reports/`, run the following in order. These commands use the
included data. Timings vary by computer.

```bash
python scripts/benchmark.py
python scripts/smoke_ui.py
python scripts/mutation_check.py
python scripts/analyze.py
```

To collect a **separate** snapshot from the providers, use the following
optional commands. They require internet access. Provider revisions, rate
limits and changes in membership can alter the result. The app still uses
the bundled data in `data/`.

```bash
python scripts/download_data.py --start 2021-01-01 --end 2026-12-01 --output fresh-data
python -m stocknet summary --data fresh-data/prices.csv.gz --metadata fresh-data/universe.csv
```

The [data notes](data/README.md) describe the source fields, attribution
and how to replace the default snapshot deliberately. This is a historical
comparison with a fixed constituent list and no trading costs.
