"""Offline environment and configuration checks. The storage fixture is synthetic."""

import tomllib
from datetime import timedelta
from pathlib import Path

import duckdb
import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]


def test_research_contract():
    with (ROOT / "configs" / "research.toml").open("rb") as stream:
        config = tomllib.load(stream)
    market, evaluation = config["market"], config["evaluation"]
    assert (
        market["start"] < evaluation["validation_start"] < evaluation["test_start"] < market["end"]
    )
    assert len(market["stocks"]) == len(set(market["stocks"])) > 0
    assert market["benchmark"] not in market["stocks"]
    assert config["forecast"]["horizons"] == [1, 5, 20]


def test_session_calendar_handles_holiday_and_half_day():
    with (ROOT / "configs" / "research.toml").open("rb") as stream:
        market = tomllib.load(stream)["market"]
    calendar = xcals.get_calendar(market["calendar"], start=market["start"], end=market["end"])
    # Thanksgiving and the following shortened session in 2024.
    assert not calendar.is_session("2024-11-28")
    close = calendar.session_close("2024-11-29").tz_convert(market["timezone"])
    assert (close.hour, close.minute) == (13, 0)
    assert close.utcoffset() == timedelta(hours=-5)


def test_parquet_can_be_read_by_duckdb(tmp_path):
    path = tmp_path / "synthetic.parquet"
    pd.DataFrame({"sample_id": np.array([1, 2], dtype=np.int64)}).to_parquet(path, engine="pyarrow")
    assert pq.read_schema(path).names == ["sample_id"]
    with duckdb.connect(":memory:") as connection:
        rows = connection.execute(
            "SELECT sample_id FROM read_parquet(?) ORDER BY sample_id", [str(path)]
        ).fetchall()
    assert rows == [(1,), (2,)]
