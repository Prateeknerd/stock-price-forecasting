"""Trailing financial indicators for one instrument on a complete session grid."""

import numpy as np
import pandas as pd


def indicators(bars: pd.DataFrame, windows: tuple[int, ...] = (5, 10, 20, 50)) -> pd.DataFrame:
    """Calculate adjusted-price and split-adjusted-volume features at each close."""
    close = bars["close"].astype(float)
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    volume = bars["volume"].astype(float)
    log_return = np.log(close).diff()
    output = pd.DataFrame(index=bars.index)
    output["return_0"] = log_return
    for lag in (1, 2, 5, 10, 20):
        output[f"return_lag_{lag}"] = log_return.shift(lag)
    for window in windows:
        mean = close.rolling(window, min_periods=window).mean()
        output[f"price_sma_{window}"] = close / mean - 1
        output[f"return_sum_{window}"] = log_return.rolling(window, min_periods=window).sum()
        output[f"return_mean_{window}"] = log_return.rolling(window, min_periods=window).mean()
    for span in (12, 26):
        ema = close.ewm(span=span, adjust=False, min_periods=span, ignore_na=False).mean()
        output[f"price_ema_{span}"] = close / ema - 1
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    output["macd_relative"] = macd / close
    output["macd_signal_relative"] = macd.ewm(span=9, adjust=False, min_periods=9).mean() / close
    output["sma_5_20_ratio"] = close.rolling(5).mean() / close.rolling(20).mean() - 1
    output["roc_10"] = close / close.shift(10) - 1
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=14).mean()
    loss = -delta.clip(upper=0).rolling(14, min_periods=14).mean()
    denominator = gain + loss
    output["rsi_14"] = (100 * gain / denominator).where(denominator != 0, 50)
    for window in (20, 60):
        output[f"volatility_{window}"] = log_return.rolling(window).std(ddof=1) * np.sqrt(252)
    previous = close.shift(1)
    tr = pd.concat([high - low, (high - previous).abs(), (low - previous).abs()], axis=1).max(
        axis=1, skipna=False
    )
    output["atr_14_relative"] = tr.rolling(14).mean() / close
    middle = close.rolling(20).mean()
    output["bollinger_width_20"] = 4 * close.rolling(20).std(ddof=0) / middle
    output["volume_change"] = volume / volume.shift(1).replace(0, np.nan) - 1
    for window in (5, 20):
        output[f"volume_ratio_{window}"] = volume / volume.rolling(window).mean().replace(0, np.nan)
    output["day_of_week"] = bars.index.day_of_week.astype(float)
    output["month"] = bars.index.month.astype(float)
    output["quarter"] = bars.index.quarter.astype(float)
    return output.replace([np.inf, -np.inf], np.nan)
