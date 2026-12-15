"""Build a validation-only research panel without loading 2025 observations."""

import tomllib
from pathlib import Path

import duckdb
import exchange_calendars as xcals
import pandas as pd

from marketdata.archive import digest
from marketdata.sample import ROOT
from research.training import TRAIN_START, TRAIN_STOP, build_training
from src.features.pipeline import assemble


def build_panel(root: Path = ROOT) -> pd.DataFrame:
    root = Path(root)
    with (root / "configs/research.toml").open("rb") as stream:
        config = tomllib.load(stream)
    with (root / "configs/features.toml").open("rb") as stream:
        feature_config = tomllib.load(stream)
    corrected, provenance, _ = build_training(root)
    path = root / "data/snapshots" / provenance["source_snapshot"] / "bars.parquet"
    with duckdb.connect() as db:
        raw = db.execute(
            """SELECT ticker, trading_date, adj_high, adj_low, adj_close, adj_volume
               FROM read_parquet(?) WHERE trading_date >= ? AND trading_date < ?
               ORDER BY ticker, trading_date""",
            [str(path), TRAIN_START, config["evaluation"]["test_start"]],
        ).df()
    stocks = config["market"]["stocks"]
    raw = raw[raw.ticker.isin([*stocks, "SPY"])].copy()
    prior = corrected[["ticker", "trading_date", "analysis_close"]]
    joined = raw.merge(prior, on=["ticker", "trading_date"], how="left", validate="one_to_one")
    if joined.loc[joined.trading_date < pd.Timestamp(TRAIN_STOP), "analysis_close"].isna().any():
        raise ValueError("Missing reconciled training observations")
    joined["analysis_close"] = joined.analysis_close.fillna(joined.adj_close)
    factor = joined.analysis_close / joined.adj_close
    prices = pd.DataFrame(
        {
            "ticker": joined.ticker,
            "trading_date": joined.trading_date,
            "close": joined.analysis_close,
            "high": joined.adj_high * factor,
            "low": joined.adj_low * factor,
            "volume": joined.adj_volume,
        }
    )
    stop = pd.Timestamp(config["evaluation"]["test_start"])
    cal = xcals.get_calendar("XNYS", start="2015-12-01", end="2025-01-31")
    sessions = cal.sessions_in_range(TRAIN_START, stop - pd.Timedelta(days=1))
    predictors, labels = assemble(
        prices,
        sessions,
        horizons=tuple(config["forecast"]["horizons"]),
        end_exclusive=stop,
        windows=tuple(feature_config["trend_windows"]),
    )
    panel = predictors.merge(labels, on=["ticker", "trading_date"], validate="one_to_one")
    panel = panel.merge(
        prices[prices.ticker != "SPY"][["ticker", "trading_date", "close"]],
        on=["ticker", "trading_date"],
        validate="one_to_one",
    )
    for h in config["forecast"]["horizons"]:
        mapping = pd.Series(sessions, index=sessions).shift(-h)
        panel[f"maturity_{h}"] = panel.trading_date.map(mapping)
    if digest(path) != provenance["source_parquet_sha256"]:
        raise ValueError("Source snapshot changed")
    return panel
