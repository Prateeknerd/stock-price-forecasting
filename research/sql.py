from pathlib import Path

import duckdb

from .training import TRAIN_START, TRAIN_STOP


def analytics(parquet):
    with duckdb.connect() as db:
        db.sql(
            """SELECT trading_date, ticker, volume,
                      ln(analysis_close) - lag(ln(analysis_close)) OVER
                          (PARTITION BY ticker ORDER BY trading_date) AS r
               FROM read_parquet(?) WHERE trading_date >= ? AND trading_date < ?""",
            params=[str(parquet), TRAIN_START, TRAIN_STOP],
        ).create_view("session_returns")
        queries = Path(__file__).with_name("analytics.sql").read_text().split(";")
        return [db.execute(query).df() for query in queries if query.strip()]
