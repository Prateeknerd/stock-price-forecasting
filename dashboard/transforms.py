"""Presentation transformations over API results; no model inference."""

import numpy as np
import pandas as pd

LABELS = {
    "zero": "Zero Return",
    "mean": "Historical Mean",
    "ridge": "Ridge Regression",
    "xgboost": "Original XGBoost",
    "lightgbm": "Original LightGBM",
    "optimized_xgboost": "Optimized XGBoost",
    "optimized_lightgbm": "Optimized LightGBM",
    "lstm": "LSTM",
}


def frame(rows, date_column="trading_date"):
    data = pd.DataFrame(rows)
    if not data.empty and date_column in data:
        data[date_column] = pd.to_datetime(data[date_column], errors="coerce").dt.tz_localize(None)
        data = data.dropna(subset=[date_column]).sort_values(date_column).reset_index(drop=True)
    return data


def normalized(data):
    if data.empty or "adj_close" not in data:
        return data.copy()
    result = data.copy()
    first = result.adj_close.iloc[0]
    if not np.isfinite(first) or first <= 0:
        raise ValueError("Invalid adjusted reference price")
    result["normalized"] = 100 * result.adj_close / first
    result["daily_return"] = result.adj_close.pct_change(fill_method=None) * 100
    return result


def indicator_levels(history, indicators):
    data = history.merge(indicators, on=["ticker", "trading_date"], how="inner")
    for name in ("price_sma_5", "price_sma_20", "price_ema_12", "price_ema_26"):
        if name in data:
            data[name + "_level"] = data.adj_close / (1 + data[name])
    if "price_sma_20_level" in data and "bollinger_width_20" in data:
        middle = data.price_sma_20_level
        data["bollinger_upper"] = middle * (1 + data.bollinger_width_20 / 2)
        data["bollinger_lower"] = middle * (1 - data.bollinger_width_20 / 2)
    return data


def comparison(rows, period, ticker="All", horizon="All"):
    data = pd.DataFrame(rows)
    if data.empty:
        return data
    data = data[data.period == period]
    if ticker != "All":
        data = data[data.ticker == ticker]
    if horizon != "All":
        data = data[data.horizon == int(horizon)]
    metrics = [
        "return_mae",
        "return_rmse",
        "price_mae",
        "price_rmse",
        "directional_accuracy",
        "relative_mae_improvement",
    ]
    return (
        data.groupby("model", as_index=False)[metrics]
        .mean()
        .assign(model_label=lambda x: x.model.map(LABELS))
        .sort_values("relative_mae_improvement", ascending=False)
    )


def backtest(rows, rolling=20):
    data = frame(rows)
    if data.empty:
        return data
    data["absolute_error"] = (data.predicted_return - data.actual_return).abs()
    data["rolling_mae"] = data.absolute_error.rolling(rolling, min_periods=rolling).mean()
    return data


def interval_rows(response):
    items = response.get("intervals", [])
    if not isinstance(items, list):
        raise ValueError("Invalid interval data")
    rows = []
    for item in items:
        lower, upper = float(item["lower_price"]), float(item["upper_price"])
        level = float(item["nominal_coverage"])
        if not (0 < level < 1 and np.isfinite([lower, upper]).all() and lower <= upper):
            raise ValueError("Invalid interval bounds")
        rows.append({"coverage": level, "lower": lower, "upper": upper})
    return pd.DataFrame(rows, columns=["coverage", "lower", "upper"])


def shap_rows(response):
    rows = response.get("contributions")
    if not isinstance(rows, list):
        raise ValueError("Invalid explanation data")
    data = pd.DataFrame(rows)
    if not data.empty and not {"feature", "feature_value", "shap_value"}.issubset(data.columns):
        raise ValueError("Invalid explanation fields")
    return data
