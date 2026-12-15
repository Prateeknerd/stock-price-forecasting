"""Synthetic inputs for indicator, alignment and leakage regression tests."""

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import pytest

from src.features.indicators import indicators
from src.features.pipeline import assemble
from src.features.targets import targets


@pytest.fixture
def data():
    dates = pd.bdate_range("2020-01-01", periods=100)
    pieces = []
    for ticker, base in (("AAPL", 100), ("MSFT", 200), ("SPY", 300)):
        close = base + np.arange(len(dates), dtype=float)
        pieces.append(
            pd.DataFrame(
                {
                    "ticker": ticker,
                    "trading_date": dates,
                    "close": close,
                    "high": close + 2,
                    "low": close - 1,
                    "volume": np.arange(100) + 1000.0,
                }
            )
        )
    return pd.concat(pieces, ignore_index=True), dates


def test_indicators_known_values(data):
    frame, dates = data
    bars = frame[frame.ticker == "AAPL"].set_index("trading_date")
    result = indicators(bars)
    assert result.loc[dates[20], "return_sum_5"] == pytest.approx(np.log(120 / 115))
    assert result.loc[dates[20], "price_sma_5"] == pytest.approx(120 / 118 - 1)
    assert result.loc[dates[20], "rsi_14"] == pytest.approx(100)
    assert result.loc[dates[20], "atr_14_relative"] == pytest.approx(3 / 120)
    assert result.loc[dates[20], "volume_ratio_5"] == pytest.approx(1020 / 1018)
    assert result.loc[dates[20], "day_of_week"] == dates[20].day_of_week
    assert np.isnan(result.loc[dates[18], "volatility_20"])
    assert result.loc[dates[40], "macd_relative"] > 0
    alpha12, alpha26 = 2 / 13, 2 / 27
    ema12 = ema26 = 100.0
    for value in range(101, 141):
        ema12 = alpha12 * value + (1 - alpha12) * ema12
        ema26 = alpha26 * value + (1 - alpha26) * ema26
    assert result.loc[dates[40], "macd_relative"] == pytest.approx((ema12 - ema26) / 140)
    assert result.loc[dates[40], "bollinger_width_20"] > 0


@pytest.mark.parametrize("boundary", ["2022-01-01", "2025-01-01"])
def test_targets_and_boundaries(boundary):
    end = pd.Timestamp(boundary)
    dates = pd.bdate_range(end - pd.Timedelta(days=60), periods=55)
    prices = pd.Series(np.exp(np.arange(len(dates)) * 0.01), index=dates)
    result = targets(prices, (1, 5, 20), end)
    for h in (1, 5, 20):
        for origin in dates:
            maturity = dates.get_loc(origin) + h
            value = result.loc[origin, f"target_{h}"]
            if maturity < len(dates) and dates[maturity] < end:
                assert value == pytest.approx(h * 0.01)
            else:
                assert pd.isna(value)
    prices.iloc[10] = np.nan
    assert pd.isna(targets(prices, (5,), end).iloc[6, 0])


def test_leakage_and_ticker_isolation(data):
    frame, dates = data
    baseline, y = assemble(frame, dates)
    altered = frame.copy()
    future = altered.trading_date > dates[70]
    altered.loc[future, ["close", "high", "low", "volume"]] *= 2
    changed, _ = assemble(altered, dates)
    mask = baseline.trading_date <= dates[70]
    pd.testing.assert_frame_equal(baseline[mask], changed[mask])
    altered = frame.copy()
    altered.loc[altered.ticker == "MSFT", ["close", "high", "low", "volume"]] *= 1.5
    changed, _ = assemble(altered, dates)
    pd.testing.assert_frame_equal(
        baseline[baseline.ticker == "AAPL"], changed[changed.ticker == "AAPL"]
    )
    assert not any(c.startswith("target_") for c in baseline)
    assert set(y.columns) == {"trading_date", "ticker", "target_1", "target_5", "target_20"}


def test_missing_session_fails(data):
    frame, dates = data
    with pytest.raises(ValueError, match="sessions"):
        assemble(frame.drop(frame.index[10]), dates)


def test_benchmark_timing(data):
    frame, dates = data
    baseline, _ = assemble(frame, dates)
    altered = frame.copy()
    future = (altered.ticker == "SPY") & (altered.trading_date > dates[70])
    altered.loc[future, ["close", "high", "low"]] *= 3
    changed, _ = assemble(altered, dates)
    cutoff = baseline.trading_date <= dates[70]
    pd.testing.assert_frame_equal(baseline[cutoff], changed[cutoff])
    value = baseline.loc[
        (baseline.ticker == "AAPL") & (baseline.trading_date == dates[20]), "spy_return"
    ].iloc[0]
    assert value == pytest.approx(np.log(320 / 319))


def test_holiday_target_uses_sessions():
    calendar = xcals.get_calendar("XNYS", start="2024-01-01", end="2025-01-31")
    sessions = calendar.sessions_in_range("2024-11-27", "2024-12-02")
    assert list(sessions.strftime("%Y-%m-%d")) == ["2024-11-27", "2024-11-29", "2024-12-02"]
    values = pd.Series([100.0, 102.0, 104.0], index=sessions)
    result = targets(values, (1, 2), pd.Timestamp("2024-12-03"))
    assert result.iloc[0]["target_1"] == pytest.approx(np.log(1.02))
    assert result.iloc[0]["target_2"] == pytest.approx(np.log(1.04))
