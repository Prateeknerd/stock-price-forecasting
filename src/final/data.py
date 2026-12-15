"""Build frozen 2025 forecast origins from the authenticated private snapshot."""

from pathlib import Path

import duckdb
import exchange_calendars as xcals
import pandas as pd

from marketdata.sample import ROOT
from research.training import TRAIN_START, build_training
from src.baselines.models import feature_list
from src.features.pipeline import assemble
from src.final.freeze import SOURCE


def test_panel(root: Path = ROOT) -> pd.DataFrame:
    """This function accesses held-out data and must only run after the freeze."""
    root = Path(root)
    corrected, _, _ = build_training(root)
    path = root / "data/snapshots" / SOURCE / "bars.parquet"
    with duckdb.connect() as db:
        raw = db.execute(
            """SELECT ticker, trading_date, adj_high, adj_low, adj_close, adj_volume
               FROM read_parquet(?) WHERE trading_date >= ? AND trading_date < ?
               ORDER BY ticker, trading_date""",
            [str(path), TRAIN_START, pd.Timestamp("2026-01-01")],
        ).df()
    raw = raw[raw.ticker.isin(["AAPL", "MSFT", "SPY"])].copy()
    previous = corrected[["ticker", "trading_date", "analysis_close"]]
    frame = raw.merge(previous, on=["ticker", "trading_date"], how="left", validate="one_to_one")
    if frame.loc[frame.trading_date < "2022-01-01", "analysis_close"].isna().any():
        raise ValueError("Missing reconciled prices")
    frame["analysis_close"] = frame.analysis_close.fillna(frame.adj_close)
    factor = frame.analysis_close / frame.adj_close
    prices = pd.DataFrame(
        {
            "ticker": frame.ticker,
            "trading_date": frame.trading_date,
            "close": frame.analysis_close,
            "high": frame.adj_high * factor,
            "low": frame.adj_low * factor,
            "volume": frame.adj_volume,
        }
    )
    calendar = xcals.get_calendar("XNYS", start="2015-12-01", end="2026-01-31")
    sessions = calendar.sessions_in_range(TRAIN_START, "2025-12-31")
    x, y = assemble(prices, sessions, horizons=(1, 5, 20), end_exclusive=pd.Timestamp("2026-01-01"))
    panel = x.merge(y, on=["ticker", "trading_date"], validate="one_to_one")
    panel = panel.merge(
        prices[prices.ticker != "SPY"][["ticker", "trading_date", "close"]],
        on=["ticker", "trading_date"],
        validate="one_to_one",
    )
    for h in (1, 5, 20):
        panel[f"maturity_{h}"] = panel.trading_date.map(
            pd.Series(sessions, index=sessions).shift(-h)
        )
    if len(feature_list(panel)) != 34:
        raise ValueError("Unexpected number of predictors")
    return panel
