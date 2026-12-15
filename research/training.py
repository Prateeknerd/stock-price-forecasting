"""Construct a private, provenance-linked training view of the frozen snapshot."""

import hashlib
import json
import tomllib
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from marketdata.archive import atomic_write, digest
from marketdata.sample import ROOT

TRAIN_START, TRAIN_STOP = date(2016, 1, 1), date(2022, 1, 1)


def training_rows(parquet, start, stop):
    if not TRAIN_START <= start < stop <= TRAIN_STOP:
        raise ValueError("Analysis range must lie inside 2016–2021.")
    with duckdb.connect() as db:
        return db.execute(
            """SELECT trading_date, ticker, close, adj_close, volume
               FROM read_parquet(?) WHERE trading_date >= ? AND trading_date < ?
               ORDER BY ticker, trading_date""",
            [str(parquet), start, stop],
        ).df()


def reconcile(frame, distributions, actions):
    """Preserve source columns. Rescale earlier SPY levels on each missing ex-date."""
    data = frame.copy()
    data["analysis_close"] = data["adj_close"].astype(float)
    spy = data.loc[data.ticker == "SPY"].set_index("trading_date").sort_index()
    factor = spy.adj_close / spy.close
    steps = factor / factor.shift()
    evidence = []
    for event in distributions:
        day, cash = pd.Timestamp(event["ex_date"]), event["usd"]
        i = spy.index.get_loc(day)
        if not 3 < i < len(spy) - 3 or cash <= 0:
            raise ValueError("Insufficient history or invalid cash distribution.")
        previous_close = spy.close.iloc[i - 1]
        observed = steps.loc[day]
        expected = 1 / (1 - cash / previous_close)
        near = steps.iloc[i - 3 : i + 4].sub(1).abs().max()
        if (
            str(day.date()) in actions
            or near > 0.0005
            or expected <= 1.0005
            or not np.isfinite(expected)
        ):
            raise ValueError("Dividend evidence changed. Review before applying a correction.")
        multiplier = observed / expected
        data.loc[(data.ticker == "SPY") & (data.trading_date < day), "analysis_close"] *= multiplier
        evidence.append(
            {
                "ex_date": str(day.date()),
                "cash_usd": cash,
                "previous_raw_close": float(previous_close),
                "observed_step": observed,
                "expected_step": expected,
                "nearby_max_absolute_step": near,
                "prior_level_multiplier": multiplier,
            }
        )
    return data, evidence


def build_training(root=ROOT):
    root = Path(root)
    with (root / "configs/eda.toml").open("rb") as f:
        policy = tomllib.load(f)
    with (root / "configs/research.toml").open("rb") as f:
        research = tomllib.load(f)
    start, stop = research["market"]["start"], research["evaluation"]["validation_start"]
    folder = root / "data/snapshots" / policy["snapshot"]
    bars = folder / "bars.parquet"
    if digest(bars) != policy["parquet_sha256"]:
        raise ValueError("Source Parquet hash mismatch.")
    manifest = json.loads((folder / "manifest.json").read_text())
    source = next(
        x
        for x in manifest["inputs"]
        if x["request"]["ticker"] == "SPY" and x["request"]["endpoint"] == "v1/corporate-actions"
    )
    archive = root / "data/raw/objects" / (source["sha256"] + ".json")
    if digest(archive) != source["sha256"]:
        raise ValueError("SPY action archive hash mismatch.")
    actions = {
        r["ex_date"]: r["rate"]
        for r in json.loads(archive.read_text())
        if r["action_type"] == "cash_dividends" and str(start) <= r["ex_date"] < str(stop)
    }
    data = training_rows(bars, start, stop)
    data, evidence = reconcile(data, policy["distribution"], actions)
    spy = data[data.ticker == "SPY"].set_index("trading_date")
    factors = spy.adj_close / spy.close
    times = pd.to_datetime(list(actions))
    expected = 1 / (
        1 - pd.Series(actions, dtype=float).set_axis(times) / spy.close.shift().loc[times]
    )
    error = ((factors / factors.shift()).loc[times] / expected - 1).abs()
    if error.empty or error.max() > 0.0005:
        raise ValueError("Recorded dividend controls disagree with the adjustment convention.")
    table = pa.Table.from_pandas(data, preserve_index=False)
    buffer = pa.BufferOutputStream()
    pq.write_table(table, buffer, compression="zstd")
    payload = buffer.getvalue().to_pybytes()
    identity = hashlib.sha256(payload).hexdigest()
    out = root / "data/derived" / policy["policy"] / identity
    if not (out / "training.parquet").exists() or digest(out / "training.parquet") != identity:
        atomic_write(out / "training.parquet", payload)
    info = {
        "source_snapshot": policy["snapshot"],
        "source_parquet_sha256": digest(bars),
        "source_actions_sha256": source["sha256"],
        "training_start": str(start),
        "training_stop_exclusive": str(stop),
        "derived_sha256": identity,
        "policy": policy["policy"],
        "us_ex_dates": policy["us_ex_dates"],
        "distribution_amounts": policy["distribution_amounts"],
        "control_events": len(error),
        "max_control_relative_error": float(error.max()),
        "corrections": evidence,
    }
    atomic_write(out / "manifest.json", json.dumps(info, indent=2).encode())
    return data, info, out / "training.parquet"
