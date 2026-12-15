"""Build and evaluate empirical intervals without refitting forecasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from marketdata.archive import atomic_write, digest
from marketdata.sample import ROOT
from src.uncertainty.calibration import (
    LEVELS,
    MINIMUM,
    WINDOW,
    historical_inputs,
    quantile_radius,
    verify_calibration,
)


def add_interval(frame: pd.DataFrame, radius: float, level: float, count: int):
    if not np.isfinite(radius) or radius < 0 or not 0 < level < 1:
        raise ValueError("Invalid interval radius or coverage")
    result = frame.copy()
    result["level"] = level
    result["calibration_count"] = count
    result["lower_return"] = result.predicted_return - radius
    result["upper_return"] = result.predicted_return + radius
    result["lower_price"] = result.origin_price * np.exp(result.lower_return)
    result["upper_price"] = result.origin_price * np.exp(result.upper_return)
    if not np.isfinite(result[["lower_price", "upper_price"]].to_numpy()).all():
        raise ValueError("Non-finite price interval")
    return result


def interval_scores(frame: pd.DataFrame):
    if (frame.lower_return > frame.upper_return).any():
        raise ValueError("Interval bounds are reversed")
    if not frame.level.between(0, 1, inclusive="neither").all():
        raise ValueError("Invalid coverage level")
    lower, upper, actual = frame.lower_return, frame.upper_return, frame.actual_return
    alpha = 1 - frame.level
    width = upper - lower
    score = width + 2 / alpha * ((lower - actual).clip(lower=0) + (actual - upper).clip(lower=0))
    return pd.DataFrame(
        {
            "covered": (actual >= lower) & (actual <= upper),
            "return_width": width,
            "price_width": frame.upper_price - frame.lower_price,
            "winkler_score": score,
        },
        index=frame.index,
    )


def validation_intervals(history):
    records = []
    for _, group in history.groupby(["ticker", "horizon", "model"], sort=True):
        group = group.sort_values("trading_date").reset_index(drop=True)
        dates = group.trading_date.to_numpy()
        maturities = group.maturity.to_numpy()
        errors = np.abs(group.actual_return.to_numpy() - group.predicted_return.to_numpy())
        radius_table = {level: np.full(len(group), np.nan) for level in LEVELS}
        counts = np.zeros(len(group), dtype=int)
        for i, origin in enumerate(dates):
            eligible = np.flatnonzero((dates[:i] < origin) & (maturities[:i] < origin))[-WINDOW:]
            counts[i] = len(eligible)
            if counts[i] >= MINIMUM:
                for level in LEVELS:
                    radius_table[level][i] = quantile_radius(errors[eligible], level)
        for level in LEVELS:
            available = np.isfinite(radius_table[level])
            if not available.any():
                continue
            part = group.loc[available].copy()
            radii = radius_table[level][available]
            part["level"], part["calibration_count"] = level, counts[available]
            part["lower_return"] = part.predicted_return - radii
            part["upper_return"] = part.predicted_return + radii
            part["lower_price"] = part.origin_price * np.exp(part.lower_return)
            part["upper_price"] = part.origin_price * np.exp(part.upper_return)
            records.append(part)
    if not records:
        raise ValueError("No validation interval meets minimum calibration size")
    result = pd.concat(records, ignore_index=True)
    result["period"] = "validation"
    return result


def generate_validation(root: Path = ROOT):
    root = Path(root)
    verify_calibration(root)
    history, _ = historical_inputs(root)
    intervals = validation_intervals(history)
    output = root / "data/uncertainty/validation_intervals.parquet"
    intervals.to_parquet(output, index=False)
    return output


def generate_supplementary(root: Path = ROOT):
    """Evaluate frozen pre-2025 radii on the previously opened 2025 point forecasts."""
    root = Path(root)
    spec = verify_calibration(root)
    directory = root / "data/uncertainty"
    marker = directory / "supplementary_started"
    with marker.open("x", encoding="utf-8") as stream:
        stream.write(digest(directory / "freeze.json"))
    # The supplementary test is opened only after the calibration freeze check.
    test = pd.read_parquet(root / "data/final/test_forecasts.parquet")
    if test.trading_date.min() < pd.Timestamp("2025-01-01") or test.maturity.max() >= pd.Timestamp(
        "2026-01-01"
    ):
        raise ValueError("Unexpected supplementary test dates")
    calibration = pd.read_parquet(directory / "calibration.parquet")
    results = []
    for (ticker, horizon, model, level), cell in calibration.groupby(
        ["ticker", "horizon", "model", "level"]
    ):
        if len(cell) != 1:
            raise ValueError("Duplicate calibration settings")
        group = test[(test.ticker == ticker) & (test.horizon == horizon) & (test.model == model)]
        if group.empty:
            raise ValueError("Missing supplementary model forecasts")
        item = cell.iloc[0]
        results.append(add_interval(group, item.radius, level, int(item["count"])))
    result = pd.concat(results, ignore_index=True)
    result["period"] = "supplementary_2025"
    path = directory / "supplementary_intervals.parquet"
    result.to_parquet(path, index=False)
    atomic_write(directory / "supplementary_complete", digest(path).encode())
    if digest(directory / "calibration.parquet") != spec["calibration_sha256"]:
        raise ValueError("Calibration changed during supplementary evaluation")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=["validation", "supplementary"])
    args = parser.parse_args()
    print(generate_validation() if args.period == "validation" else generate_supplementary())
