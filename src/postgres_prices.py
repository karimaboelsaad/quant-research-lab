import argparse
import os

import pandas as pd

from src.config import DEFAULT_CONFIG_PATH, load_config
from src.data import validate_price_data


PRICE_QUERY = """
SELECT trading_date, ticker, adjusted_close
FROM daily_prices
WHERE dataset_id = %s
  AND panel = %s
  AND ticker = ANY(%s)
ORDER BY trading_date, ticker
"""


def connect_postgres():
    import psycopg

    conninfo = os.environ.get("QUANT_POSTGRES_DSN", "host=localhost dbname=quant_research")
    return psycopg.connect(conninfo, connect_timeout=5)


def load_price_panel(connection, dataset_id, panel, tickers):
    with connection.cursor() as cursor:
        cursor.execute(PRICE_QUERY, (dataset_id, panel, list(tickers)))
        rows = cursor.fetchall()

    if not rows:
        raise ValueError(f"No {panel} prices found for dataset {dataset_id!r}.")

    prices = pd.DataFrame(rows, columns=["Date", "Ticker", "AdjustedClose"])
    price_panel = prices.pivot(index="Date", columns="Ticker", values="AdjustedClose")
    price_panel = price_panel.rename_axis(columns=None).reset_index()
    price_panel = validate_price_data(price_panel, tickers)

    return price_panel[["Date", *tickers]]


def load_postgres_price_panels(connection, dataset_id, data_config):
    portfolio_tickers = data_config["multi_asset_tickers"]
    pair_tickers = data_config["pair_tickers"]
    portfolio = load_price_panel(connection, dataset_id, "portfolio", portfolio_tickers)
    pair = load_price_panel(connection, dataset_id, "pair", pair_tickers)
    pair = pair.rename(columns={pair_tickers[0]: "CloseA", pair_tickers[1]: "CloseB"})

    return portfolio, pair


def load_postgres_research_inputs(dataset_id, data_config):
    from psycopg import IsolationLevel

    with connect_postgres() as connection:
        connection.read_only = True
        connection.isolation_level = IsolationLevel.REPEATABLE_READ
        with connection.cursor() as cursor:
            cursor.execute("SELECT portfolio_sha256, pair_sha256 FROM datasets WHERE dataset_id = %s", (dataset_id,))
            source_hashes = cursor.fetchone()

        if source_hashes is None:
            raise ValueError(f"Unknown PostgreSQL dataset {dataset_id!r}.")

        portfolio, pair = load_postgres_price_panels(connection, dataset_id, data_config)

    panels = {}
    for name, prices, tickers, source_hash in [
        ("portfolio", portfolio, data_config["multi_asset_tickers"], source_hashes[0]),
        ("pair", pair, data_config["pair_tickers"], source_hashes[1])
    ]:
        panels[name] = {
            "tickers": tickers,
            "source_file_sha256": source_hash,
            "rows": len(prices),
            "start_date": prices["Date"].iloc[0].date().isoformat(),
            "end_date": prices["Date"].iloc[-1].date().isoformat()
        }

    return portfolio, pair, {"dataset_id": dataset_id, "panels": panels}


def main():
    parser = argparse.ArgumentParser(description="Preview the research price panels loaded from PostgreSQL.")
    parser.add_argument("--dataset-id", required=True, help="Dataset ID registered in PostgreSQL.")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH, help="Research configuration with the panel tickers.")
    args = parser.parse_args()

    data_config = load_config(args.config)["data"]
    with connect_postgres() as connection:
        connection.read_only = True
        portfolio, pair = load_postgres_price_panels(connection, args.dataset_id, data_config)

    for name, prices in [("Portfolio", portfolio), ("Pair", pair)]:
        print(f"{name}: {len(prices):,} dates")
        print(prices.head(3).to_string(index=False, float_format=lambda price: f"{price:.10f}"))


if __name__ == "__main__":
    main()
