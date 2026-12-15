"""Parameterized DuckDB inspection of private training features."""

from pathlib import Path

import duckdb


def coverage(path: Path) -> list[tuple]:
    with duckdb.connect() as db:
        return db.execute(
            """SELECT ticker, count(*) AS sessions, count(volatility_60) AS volatility_coverage,
                      count(market_corr_60) AS correlation_coverage
               FROM read_parquet(?) GROUP BY ticker ORDER BY ticker""",
            [str(path)],
        ).fetchall()


def distribution(path: Path, ticker: str) -> tuple:
    with duckdb.connect() as db:
        return db.execute(
            """SELECT min(rsi_14), median(rsi_14), max(rsi_14),
                      quantile_cont(volatility_20, 0.95)
               FROM read_parquet(?) WHERE ticker = ?""",
            [str(path), ticker],
        ).fetchone()
