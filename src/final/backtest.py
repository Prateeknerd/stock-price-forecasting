"""Combine stored walk-forward validation forecasts with the frozen test."""

from pathlib import Path

import pandas as pd

from marketdata.archive import digest
from marketdata.sample import ROOT
from src.optimization.report import current


def historical(root: Path = ROOT):
    root = Path(root)
    sources = [
        root / "data/baselines/validation_forecasts.parquet",
        current(root / "data/boosting") / "validation_forecasts.parquet",
        current(root / "data/sequence") / "validation_forecasts.parquet",
        current(root / "data/optimization") / "validation_forecasts.parquet",
    ]
    frames = []
    for source in sources:
        frame = pd.read_parquet(source).copy()
        frame["model_version"] = "validation-forecast-sha256:" + digest(source)
        frames.append(frame)
    validation = pd.concat(frames, ignore_index=True)
    validation["period"] = "validation"
    validation["error"] = validation.predicted_return - validation.actual_return
    test = pd.read_parquet(root / "data/final/test_forecasts.parquet")
    test["period"] = "test"
    result = pd.concat([validation, test], ignore_index=True)
    keys = ["ticker", "trading_date", "horizon", "model"]
    if result.duplicated(keys).any():
        raise ValueError("Duplicate backtest forecasts")
    if result.maturity.isna().any() or (result.maturity <= result.trading_date).any():
        raise ValueError("Invalid maturity")
    result = result.sort_values(keys).reset_index(drop=True)
    result.to_parquet(root / "data/final/historical_forecasts.parquet", index=False)
    return result


if __name__ == "__main__":
    print("Historical forecasts:", len(historical()))
