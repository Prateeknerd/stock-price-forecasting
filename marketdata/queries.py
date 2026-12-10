"""Read a private Parquet snapshot with parameterized, in-memory DuckDB queries."""

from datetime import date
from pathlib import Path

import duckdb
import pyarrow as pa

SUMMARY = """
    SELECT ticker, count(*) AS records, min(trading_date) AS first_session,
           max(trading_date) AS last_session,
           count(*) - count(DISTINCT trading_date) AS duplicate_sessions,
           count(*) FILTER (
               WHERE open IS NULL OR high IS NULL OR low IS NULL OR close IS NULL
                  OR adj_open IS NULL OR adj_high IS NULL OR adj_low IS NULL OR adj_close IS NULL
                  OR volume IS NULL OR adj_volume IS NULL OR currency IS NULL OR market IS NULL
                  OR trading_date IS NULL OR scheduled_close IS NULL OR bar_timestamp IS NULL
           ) AS incomplete_rows
    FROM read_parquet(?) GROUP BY ticker ORDER BY ticker
"""


def summary(path: Path):
    with duckdb.connect() as db:
        result = db.execute(SUMMARY, [str(path)])
        names = [col[0] for col in result.description]
        return [dict(zip(names, row, strict=True)) for row in result.fetchall()]


def history(path: Path, ticker: str, start: date, end: date):
    with duckdb.connect() as db:
        return db.sql(
            """SELECT * FROM read_parquet(?) WHERE ticker = ? AND trading_date BETWEEN ? AND ?
               ORDER BY trading_date""",
            params=[str(path), ticker, start, end],
        ).to_arrow_table()


def missing_sessions(path: Path, tickers: list[str], days: list[date]):
    expected = pa.table({"trading_date": pa.array(days, type=pa.date32())})
    with duckdb.connect() as db:
        db.register("sessions", expected)
        return db.execute(
            """SELECT t.ticker, s.trading_date FROM unnest(?::VARCHAR[]) t(ticker)
               CROSS JOIN sessions s
               ANTI JOIN read_parquet(?) b ON b.ticker=t.ticker AND b.trading_date=s.trading_date
               ORDER BY t.ticker, s.trading_date""",
            [tickers, str(path)],
        ).fetchall()
