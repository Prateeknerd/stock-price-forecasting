"""Build training-only feature and target datasets from the verified snapshot."""

import hashlib
import json
import logging
import tomllib
from pathlib import Path

import duckdb
import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from marketdata.archive import atomic_write, digest
from marketdata.sample import ROOT
from research.training import TRAIN_START, TRAIN_STOP, build_training

from .indicators import indicators
from .targets import targets

LOG = logging.getLogger(__name__)
HORIZONS = (1, 5, 20)
TRAIN_BOUNDARY = pd.Timestamp(TRAIN_STOP)


def assemble(
    data: pd.DataFrame,
    sessions: pd.DatetimeIndex,
    *,
    horizons: tuple[int, ...] = HORIZONS,
    end_exclusive: pd.Timestamp = TRAIN_BOUNDARY,
    windows: tuple[int, ...] = (5, 10, 20, 50),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return separate aligned predictors and direct labels for AAPL and MSFT."""
    if data.duplicated(["ticker", "trading_date"]).any():
        raise ValueError("Duplicate ticker/session")
    by_ticker = {}
    for ticker, group in data.groupby("ticker", sort=True):
        frame = group.set_index("trading_date").sort_index()
        if not frame.index.equals(sessions):
            raise ValueError(f"{ticker}: observations do not match expected exchange sessions")
        if frame[["close", "high", "low", "volume"]].isna().any().any():
            raise ValueError(f"{ticker}: missing required observations")
        if not np.isfinite(frame[["close", "high", "low", "volume"]].to_numpy()).all():
            raise ValueError(f"{ticker}: non-finite observation")
        if (frame[["close", "high", "low"]] <= 0).any().any() or (frame["volume"] < 0).any():
            raise ValueError(f"{ticker}: invalid price or volume")
        if ((frame["low"] > frame["close"]) | (frame["high"] < frame["close"])).any():
            raise ValueError(f"{ticker}: inconsistent high/low")
        by_ticker[ticker] = frame
    if "SPY" not in by_ticker:
        raise ValueError("SPY benchmark is required")
    if (
        not {5, 20}.issubset(windows)
        or any(w < 2 for w in windows)
        or len(set(windows)) != len(windows)
    ):
        raise ValueError("Distinct windows must include 5 and 20 and be at least 2")
    market = by_ticker["SPY"]["close"]
    market_return = np.log(market).diff()
    features, labels = [], []
    for ticker, frame in by_ticker.items():
        if ticker == "SPY":
            continue
        x = indicators(frame, windows)
        x["spy_return"] = market_return
        x["spy_return_20"] = market_return.rolling(20).sum()
        x["relative_return_20"] = x["return_sum_20"] - x["spy_return_20"]
        x["market_corr_60"] = x["return_0"].rolling(60).corr(market_return)
        x.insert(0, "ticker", ticker)
        y = targets(frame["close"], horizons, end_exclusive)
        y.insert(0, "ticker", ticker)
        features.append(x)
        labels.append(y)
    if not features:
        raise ValueError("At least one stock is required")
    return pd.concat(features).rename_axis("trading_date").reset_index(), pd.concat(
        labels
    ).rename_axis("trading_date").reset_index()


def run(root: Path = ROOT) -> Path:
    root = Path(root)
    with (root / "configs/research.toml").open("rb") as stream:
        config = tomllib.load(stream)
    with (root / "configs/features.toml").open("rb") as stream:
        feature_config = tomllib.load(stream)
    corrected, provenance, _ = build_training(root)
    source = root / "data/snapshots" / provenance["source_snapshot"] / "bars.parquet"
    with duckdb.connect() as db:
        ohlcv = db.execute(
            """SELECT ticker, trading_date, adj_high, adj_low, adj_close, adj_volume
               FROM read_parquet(?) WHERE trading_date >= ? AND trading_date < ?
               ORDER BY ticker, trading_date""",
            [str(source), TRAIN_START, TRAIN_STOP],
        ).df()
    joined = corrected.merge(ohlcv, on=["ticker", "trading_date"], validate="one_to_one")
    universe = [*config["market"]["stocks"], config["market"]["benchmark"]]
    if config["market"]["benchmark"] != "SPY":
        raise ValueError("SPY benchmark is required")
    joined = joined[joined.ticker.isin(universe)].copy()
    if joined.ticker.nunique() != len(universe):
        raise ValueError("Configured stocks and SPY must exist in the source")
    factor = joined["analysis_close"] / joined["adj_close_x"]
    frame = pd.DataFrame(
        {
            "ticker": joined["ticker"],
            "trading_date": joined["trading_date"],
            "close": joined["analysis_close"],
            "high": joined["adj_high"] * factor,
            "low": joined["adj_low"] * factor,
            "volume": joined["adj_volume"],
        }
    )
    calendar = xcals.get_calendar("XNYS", start="2015-12-01", end="2022-01-31")
    sessions = calendar.sessions_in_range(
        TRAIN_START, pd.Timestamp(TRAIN_STOP) - pd.Timedelta(days=1)
    )
    horizons = tuple(config["forecast"]["horizons"])
    predictors, labels = assemble(
        frame, sessions, horizons=horizons, windows=tuple(feature_config["trend_windows"])
    )
    directory = root / "data/features/training-v1"
    directory.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, table in (("features", predictors), ("targets", labels)):
        output = pa.BufferOutputStream()
        schema = pa.schema(
            [("trading_date", pa.timestamp("ns")), ("ticker", pa.string())]
            + [(column, pa.float64()) for column in table.columns[2:]]
        )
        arrow = pa.Table.from_pandas(table, schema=schema, preserve_index=False)
        pq.write_table(arrow, output, compression="zstd")
        payload = output.getvalue().to_pybytes()
        identity = hashlib.sha256(payload).hexdigest()
        path = directory / f"{name}-{identity}.parquet"
        if not path.exists() or digest(path) != identity:
            atomic_write(path, payload)
        hashes[name] = {"sha256": identity, "file": path.name, "rows": len(table)}
    if digest(source) != provenance["source_parquet_sha256"]:
        raise ValueError("Source snapshot changed")
    manifest = {
        "version": 1,
        "source_snapshot": provenance["source_snapshot"],
        "source_sha256": provenance["source_parquet_sha256"],
        "corrected_training_sha256": provenance["derived_sha256"],
        "start": str(TRAIN_START),
        "end_exclusive": str(TRAIN_STOP),
        "calendar": "XNYS",
        "calendar_version": xcals.__version__,
        "feature_config": feature_config,
        "horizons": horizons,
        "outputs": hashes,
        "predictor_columns": list(predictors.columns[2:]),
    }
    content = json.dumps(manifest, indent=2, sort_keys=True).encode()
    atomic_write(directory / "manifest.json", content)
    LOG.info("Stored %s predictors for %s rows", len(predictors.columns) - 2, len(predictors))
    return directory


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(run())
