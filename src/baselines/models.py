"""Purged annual baseline forecasting and evaluation."""

import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ALPHAS = (0.1, 10.0, 1000.0)


def feature_list(panel: pd.DataFrame) -> list[str]:
    excluded = {"ticker", "trading_date", "close", "relative_return_20"}
    return [
        column
        for column in panel.columns
        if column not in excluded
        and not column.startswith(("target_", "maturity_", "return_mean_"))
    ]


def split_fold(panel, ticker, horizon, year, features):
    data = panel[panel.ticker == ticker].copy()
    first = data.loc[data.trading_date.dt.year == year, "trading_date"].min()
    if pd.isna(first):
        raise ValueError("Validation year has no sessions")
    stop = pd.Timestamp(year + 1, 1, 1)
    target, maturity = f"target_{horizon}", f"maturity_{horizon}"
    eligible = data[features].notna().all(axis=1) & data[target].notna()
    train = data[eligible & (data.trading_date < first) & (data[maturity] < first)]
    validation = data[
        eligible
        & (data.trading_date >= first)
        & (data.trading_date < stop)
        & (data[maturity] < stop)
    ]
    if train.empty or validation.empty:
        raise ValueError("No eligible training or validation observations")
    return train, validation


def ridge(alpha):
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )


def choose_alpha(panel, ticker, horizon, features):
    """Select once from 2019–2021 chronological inner folds by equal-fold MAE."""
    losses = {a: [] for a in ALPHAS}
    for year in (2019, 2020, 2021):
        train, validation = split_fold(panel, ticker, horizon, year, features)
        for alpha in ALPHAS:
            model = ridge(alpha)
            model.fit(train[features], train[f"target_{horizon}"])
            losses[alpha].append(
                np.abs(validation[f"target_{horizon}"] - model.predict(validation[features])).mean()
            )
    return min(ALPHAS, key=lambda a: (np.mean(losses[a]), a)), losses


def predictions(train, validation, horizon, features, alpha):
    """Fit separate models for one ticker/horizon/fold and return common origins."""
    actual = validation[f"target_{horizon}"].to_numpy()
    base_price = validation.close.to_numpy()
    results = {}
    for model in ("zero", "mean", "ridge"):
        start = time.perf_counter()
        fitted = None
        if model == "mean":
            mean_daily = train["return_0"].mean()
        elif model == "ridge":
            fitted = ridge(alpha)
            fitted.fit(train[features], train[f"target_{horizon}"])
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        if model == "zero":
            estimate = np.zeros(len(validation))
        elif model == "mean":
            estimate = np.full(len(validation), horizon * mean_daily)
        else:
            estimate = fitted.predict(validation[features])
        inference_seconds = time.perf_counter() - start
        records = validation[["ticker", "trading_date", f"maturity_{horizon}"]].copy()
        records = records.rename(columns={f"maturity_{horizon}": "maturity"})
        records["horizon"] = horizon
        records["model"] = model
        records["actual_return"] = actual
        records["predicted_return"] = estimate
        records["origin_price"] = base_price
        records["actual_price"] = base_price * np.exp(actual)
        records["predicted_price"] = base_price * np.exp(estimate)
        records["volatility_20"] = validation["volatility_20"].to_numpy()
        results[model] = (records, fitted, fit_seconds, inference_seconds)
    return results


def metrics(records):
    error = records.predicted_return - records.actual_return
    price_error = records.predicted_price - records.actual_price
    return {
        "return_mae": float(np.abs(error).mean()),
        "return_rmse": float(np.sqrt(np.mean(error**2))),
        "price_mae": float(np.abs(price_error).mean()),
        "price_rmse": float(np.sqrt(np.mean(price_error**2))),
        "directional_accuracy": float(
            (np.sign(records.predicted_return) == np.sign(records.actual_return)).mean()
        ),
        "flat_predictions": int((records.predicted_return == 0).sum()),
        "n": len(records),
    }
