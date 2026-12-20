-- Match each result with the run that produced it.
SELECT r.run_id, r.dataset_id, m.system, m.asset, m.net_total_return, m.sharpe_ratio
FROM research_runs AS r
JOIN strategy_metrics AS m ON r.run_id = m.run_id
WHERE r.dataset_id = :'dataset_id'
  AND m.comparison_period = 'common_oos'
  AND m.system IN ('dynamic_portfolio', 'equal_weight', 'inverse_volatility')
ORDER BY r.created_at DESC, r.run_id, m.system;

-- Group prices by ticker and check the size and date range of each panel.
SELECT panel, ticker, COUNT(*) AS observations,
       MIN(trading_date) AS first_date, MAX(trading_date) AS last_date
FROM daily_prices
WHERE dataset_id = :'dataset_id'
GROUP BY panel, ticker
ORDER BY panel, ticker;

-- Keep one row per date and look one available trading row back within each ticker.
WITH prices_with_previous AS (
    SELECT trading_date, ticker, adjusted_close,
           LAG(adjusted_close) OVER (PARTITION BY ticker ORDER BY trading_date) AS previous_close
    FROM daily_prices
    WHERE dataset_id = :'dataset_id' AND panel = 'portfolio'
)
SELECT trading_date, ticker, adjusted_close, previous_close,
       ROUND(adjusted_close / previous_close - 1, 8) AS daily_return
FROM prices_with_previous
WHERE ticker = 'SPY'
ORDER BY trading_date
LIMIT 5;

-- Inspect how PostgreSQL finds a small range of SPY prices.
EXPLAIN
SELECT trading_date, adjusted_close
FROM daily_prices
WHERE dataset_id = :'dataset_id'
  AND panel = 'portfolio' AND ticker = 'SPY'
  AND trading_date >= DATE '2025-12-01'
ORDER BY trading_date;
