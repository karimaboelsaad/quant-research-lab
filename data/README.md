# Data

## Final research inputs

The frozen experiment in `config/default.json` uses:

- multi-asset panel: SPY, TLT, and GLD;
- predefined pair: KO and PEP;
- single-asset example: SPY;
- fixed download interval: 1 January 2010 through 31 December 2025;
- daily prices automatically adjusted for corporate actions;
- an intersection calendar, retaining only dates available for every instrument in a panel.

Generate the files with:

```bash
python download_data.py
```

The command creates:

```text
data/research/prices.csv
data/research/portfolio_prices.csv
data/research/pair_prices.csv
```

These generated files are intentionally ignored by Git. `yfinance` is an independent open-source client for Yahoo Finance and states that downloaded Yahoo data is intended for personal use. The repository therefore stores the reproducible downloader and configuration rather than redistributing the downloaded observations.

The downloader explicitly passes `auto_adjust=True`. Consequently, the saved `Close` values are the adjusted close series returned by `yfinance`, rather than unadjusted exchange closes. The configured end date is exclusive, so `2026-01-01` includes observations only through 31 December 2025.

Yahoo may revise historical adjustments. Every final run must therefore record file hashes in `output/run_manifest.json`; the hash identifies the exact observations used even when the download instructions remain unchanged.

KO and PEP are predefined before the final OOS experiment. Cointegration diagnostics may be reported using training/pre-test observations, but OOS cointegration results must not be used to replace the pair after results are viewed.

## PostgreSQL research workflow

Run the commands below from the repository root. With PostgreSQL running locally, create the `quant_research` database once using `createdb -h localhost quant_research`. If you use Postgres.app, add its tools to your current terminal with `export PATH="/Applications/Postgres.app/Contents/Versions/latest/bin:$PATH"`.

### Set up the tables and import prices

```bash
psql -X -h localhost -d quant_research -v ON_ERROR_STOP=1 -f sql/schema.sql
```

With the default research CSVs already present, run:

```bash
portfolio_hash=$(shasum -a 256 data/research/portfolio_prices.csv | cut -d ' ' -f 1)
pair_hash=$(shasum -a 256 data/research/pair_prices.csv | cut -d ' ' -f 1)
psql -X -h localhost -d quant_research \
    -v dataset_id=research-2010-2025 \
    -v portfolio_sha256="$portfolio_hash" -v pair_sha256="$pair_hash" \
    -f sql/import_prices.sql
```

The import script matches the default file paths and tickers. It loads each CSV into a temporary table, rearranges the ticker columns into individual price rows, then commits both panels together. It skips existing price keys, which allows rerunning it on the same snapshot. Give refreshed CSVs a new dataset ID because their source hashes may differ.

### Preview the pandas tables and run the backtest

```bash
python -m pip install -e '.[postgres]'
python -m src.postgres_prices --dataset-id research-2010-2025
python run_research.py --postgres-dataset research-2010-2025 --output-dir output/postgres
```

The Python commands connect to `quant_research` on `localhost` by default. Set `QUANT_POSTGRES_DSN` in your environment if you use different connection settings. The backtest writes its full artifacts under the chosen output directory and saves run metadata and summary metrics in PostgreSQL. The run manifest records the queried dataset and panel metadata. Leave out `--postgres-dataset` to run from CSV.

### Query prices and results

```bash
psql -X -h localhost -d quant_research -v ON_ERROR_STOP=1 \
    -v dataset_id=research-2010-2025 -f sql/queries.sql
```

The examples join results to their runs, count prices by ticker, use `LAG()` to calculate returns, and inspect the query plan for a SPY date-range lookup.

## Legacy demonstration files

The CSV files directly under `data/` are small legacy fixtures used by the original standalone module entry points. They are not adequate for final empirical or robustness claims. The default CSV research run reads the research paths specified in `config/default.json`.

## Missing-data rule

The final research inputs require complete, positive, finite adjusted prices on a common calendar. A missing price or strategy return is an error. A numeric strategy return of zero means the strategy was in cash; missing and zero are never treated as equivalent.
