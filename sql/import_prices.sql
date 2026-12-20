\set ON_ERROR_STOP on

BEGIN;

INSERT INTO instruments (ticker)
VALUES ('SPY'), ('TLT'), ('GLD'), ('KO'), ('PEP')
ON CONFLICT (ticker) DO NOTHING;

INSERT INTO datasets (dataset_id, portfolio_sha256, pair_sha256)
VALUES (:'dataset_id', :'portfolio_sha256', :'pair_sha256')
ON CONFLICT (dataset_id) DO NOTHING;

SELECT portfolio_sha256 = :'portfolio_sha256' AND pair_sha256 = :'pair_sha256' AS same_files
FROM datasets
WHERE dataset_id = :'dataset_id'
\gset

\if :same_files
\else
DO $$ BEGIN
    RAISE EXCEPTION 'Dataset ID already refers to different source files. Choose a new dataset ID.';
END $$;
\endif

CREATE TEMP TABLE portfolio_csv (
    trading_date date PRIMARY KEY,
    spy numeric(20, 10) NOT NULL,
    tlt numeric(20, 10) NOT NULL,
    gld numeric(20, 10) NOT NULL
) ON COMMIT DROP;

\copy portfolio_csv FROM 'data/research/portfolio_prices.csv' WITH (FORMAT csv, HEADER true)

INSERT INTO daily_prices (dataset_id, panel, ticker, trading_date, adjusted_close)
SELECT :'dataset_id', 'portfolio', 'SPY', trading_date, spy FROM portfolio_csv
UNION ALL
SELECT :'dataset_id', 'portfolio', 'TLT', trading_date, tlt FROM portfolio_csv
UNION ALL
SELECT :'dataset_id', 'portfolio', 'GLD', trading_date, gld FROM portfolio_csv
ON CONFLICT (dataset_id, panel, ticker, trading_date) DO NOTHING;

CREATE TEMP TABLE pair_csv (
    trading_date date PRIMARY KEY,
    close_a numeric(20, 10) NOT NULL,
    close_b numeric(20, 10) NOT NULL
) ON COMMIT DROP;

\copy pair_csv FROM 'data/research/pair_prices.csv' WITH (FORMAT csv, HEADER true)

INSERT INTO daily_prices (dataset_id, panel, ticker, trading_date, adjusted_close)
SELECT :'dataset_id', 'pair', 'KO', trading_date, close_a FROM pair_csv
UNION ALL
SELECT :'dataset_id', 'pair', 'PEP', trading_date, close_b FROM pair_csv
ON CONFLICT (dataset_id, panel, ticker, trading_date) DO NOTHING;

SELECT panel, ticker, COUNT(*) AS price_rows
FROM daily_prices
WHERE dataset_id = :'dataset_id'
GROUP BY panel, ticker
ORDER BY panel, ticker;

COMMIT;
