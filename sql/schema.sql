BEGIN;

CREATE TABLE IF NOT EXISTS instruments (
    ticker text PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS datasets (
    dataset_id text PRIMARY KEY,
    portfolio_sha256 text NOT NULL,
    pair_sha256 text NOT NULL
);

CREATE TABLE IF NOT EXISTS daily_prices (
    dataset_id text REFERENCES datasets (dataset_id),
    panel text CHECK (panel IN ('portfolio', 'pair')),
    ticker text REFERENCES instruments (ticker),
    trading_date date,
    adjusted_close numeric(20, 10) NOT NULL
        CHECK (adjusted_close > 0 AND adjusted_close <> 'NaN'::numeric),
    PRIMARY KEY (dataset_id, panel, ticker, trading_date)
);

CREATE TABLE IF NOT EXISTS research_runs (
    run_id uuid PRIMARY KEY,
    dataset_id text NOT NULL REFERENCES datasets (dataset_id),
    config_sha256 text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS strategy_metrics (
    run_id uuid REFERENCES research_runs (run_id),
    system text,
    asset text,
    comparison_period text,
    start_date date NOT NULL,
    end_date date NOT NULL CHECK (end_date >= start_date),
    observations integer NOT NULL CHECK (observations > 0),
    net_total_return double precision NOT NULL,
    annualised_return double precision NOT NULL,
    annualised_volatility double precision,
    sharpe_ratio double precision,
    max_drawdown double precision NOT NULL,
    total_turnover double precision NOT NULL,
    total_cost double precision NOT NULL,
    PRIMARY KEY (run_id, system, asset, comparison_period)
);

CREATE INDEX IF NOT EXISTS research_runs_dataset_created_idx
    ON research_runs (dataset_id, created_at DESC);

COMMIT;
