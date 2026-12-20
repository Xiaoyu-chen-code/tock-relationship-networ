# Data sources and snapshot

The application runs from the files in this folder. It does not need to fetch live
prices when it starts. `manifest.json` records the exact download interval, actual
date range, row count, successful tickers, failed requests, source URLs and hashes.

## Prices

`prices.csv.gz` contains real daily observations obtained from the
[Yahoo Finance chart endpoint](https://query1.finance.yahoo.com/v8/finance/chart/AAPL),
the same family of endpoints used by open-source finance clients. An example
[historical-price page](https://finance.yahoo.com/quote/AAPL/history/) explains the
source. The downloader explicitly reads the provider's `adjclose` array; it never
substitutes raw `close` if adjusted prices are unavailable.

| Column | Meaning |
| --- | --- |
| `date` | Trading date in the exchange's local time zone, ISO format |
| `ticker` | Yahoo symbol; periods in index symbols become hyphens |
| `adj_close` | Closing price adjusted by the provider for splits and dividends |
| `close` | Provider close, retained for inspection and not used in correlations |
| `volume` | Provider trading volume, retained for inspection |

See Yahoo's [adjusted-close explanation](https://help.yahoo.com/kb/SLN28256.html).
Prices remain third-party data, subject to the provider's terms. The metadata
licence below does not grant a licence to Yahoo's price data.

The default requested interval is 2021-01-01 inclusive to 2026-12-01 exclusive.
The actual first and last dates are in the manifest; different securities can have
different histories. Nonpositive, nonfinite and missing adjusted-price observations
are excluded by the downloader and counted. Missing ticker/date combinations stay
missing in the analysis. No synthetic data or interpolated prices are used in the
bundled snapshot.

## Company names and sectors

`universe.csv` combines Yahoo-compatible tickers with company names, index symbols,
sectors and sub-industries. It is derived from the
[DataHub S&P 500 company dataset](https://github.com/datasets/s-and-p-500-companies),
whose source is Wikipedia's [List of S&P 500 companies](https://en.wikipedia.org/wiki/List_of_S%26P_500_companies).
The manifest pins the source commit when available and always records a content hash.

This derived company metadata is shared under
[Creative Commons Attribution-ShareAlike 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Changes: selected columns were renamed, Yahoo ticker notation was added, and rows
were sorted by ticker. The upstream Wikipedia contributors and DataHub maintainers
are credited above.

The universe is a snapshot at retrieval, not a reconstruction of historical index
membership. Delisted or removed stocks are not recovered. Multiple share classes
can represent the same company. The app explores this fixed universe; it does not
claim to backtest an investable historical S&P 500 strategy.

## Reproduce or refresh

```bash
python scripts/verify_snapshot.py
python scripts/download_data.py --start 2021-01-01 --end 2026-12-01
```

HTTP responses are cached under `data/.cache/`, which is ignored by Git and omitted
from the release ZIP. Re-running the downloader reuses that cache. Add `--refresh`
to fetch new responses. Adjusted prices and index membership can be revised by the
sources, so a new download need not have the same hash as this snapshot.

`download_failures.json` records unsuccessful requests. The script reports them
explicitly and refuses to replace the price snapshot if more than 10% of the
requested tickers fail. Exact reproducibility uses the bundled CSV and its hash;
the downloader reproduces the procedure rather than promising an immutable remote
response.
