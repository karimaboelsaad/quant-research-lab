import math

from src.postgres_prices import connect_postgres


def save_postgres_run(run_id, dataset_id, config_sha256, summary_metrics):
    metrics_rows = [
        (
            run_id, row.System, row.Asset, row.ComparisonPeriod,
            row.StartDate.date(), row.EndDate.date(), row.Observations,
            row.NetTotalReturn, row.AnnualisedReturn,
            row.AnnualisedVolatility if math.isfinite(row.AnnualisedVolatility) else None,
            row.SharpeRatio if math.isfinite(row.SharpeRatio) else None,
            row.MaxDrawdown, row.TotalTurnover, row.TotalCost
        )
        for row in summary_metrics.itertuples(index=False)
    ]

    # The connection context commits both inserts together or rolls them back on error.
    with connect_postgres() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "INSERT INTO research_runs (run_id, dataset_id, config_sha256) VALUES (%s, %s, %s)",
                (run_id, dataset_id, config_sha256)
            )
            cursor.executemany(
                """
                INSERT INTO strategy_metrics (
                    run_id, system, asset, comparison_period, start_date, end_date, observations,
                    net_total_return, annualised_return, annualised_volatility, sharpe_ratio,
                    max_drawdown, total_turnover, total_cost
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                metrics_rows
            )
