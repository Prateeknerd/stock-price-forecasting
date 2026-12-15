"""Descriptive estimates for equally spaced exchange sessions."""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

SESSIONS_PER_YEAR = 252


def describe_path(levels):
    if levels.empty or (levels <= 0).any() or not np.isfinite(levels).all():
        raise ValueError("Adjusted levels must be positive and finite.")
    if levels.index.has_duplicates or not levels.index.is_monotonic_increasing:
        raise ValueError("Session dates must be unique and ordered.")
    frame = pd.DataFrame(index=levels.index)
    frame["simple"] = levels.pct_change(fill_method=None)
    frame["log"] = np.log(levels).diff()
    frame["normalized"] = levels / levels.iloc[0] * 100
    frame["cumulative"] = levels / levels.iloc[0] - 1
    frame["peak"] = levels.cummax()
    frame["drawdown"] = levels / frame.peak - 1
    for window in (20, 60):
        frame[f"vol{window}"] = frame.log.rolling(window).std(ddof=1) * np.sqrt(SESSIONS_PER_YEAR)
    return frame


def deepest_drawdown(levels):
    path = describe_path(levels)
    trough = path.drawdown.idxmin()
    start = levels.loc[:trough][levels.loc[:trough] == path.peak.loc[trough]].index[-1]
    recovered = levels.loc[trough:][levels.loc[trough:] >= levels.loc[start]]
    end = recovered.index[0] if len(recovered) else pd.NaT
    observed_end = levels.index[-1] if pd.isna(end) else end
    return {
        "peak": start,
        "trough": trough,
        "recovery": end,
        "depth": path.drawdown.loc[trough],
        "peak_to_trough_sessions": levels.index.get_loc(trough) - levels.index.get_loc(start),
        "peak_to_recovery_or_end": levels.index.get_loc(observed_end) - levels.index.get_loc(start),
    }


def distribution(values):
    clean = values.dropna()
    return {
        "n": len(clean),
        "mean": clean.mean(),
        "median": clean.median(),
        "sd": clean.std(),
        **{f"p{q:02d}": clean.quantile(q / 100) for q in (1, 5, 25, 75, 95, 99)},
        "skew": skew(clean, bias=False),
        "excess_kurtosis": kurtosis(clean, bias=False),
    }


def correlations(returns, window=60):
    full = returns.corr()
    rolling = {}
    for i, left in enumerate(returns):
        for right in returns.columns[i + 1 :]:
            rolling[f"{left} / {right}"] = returns[left].rolling(window).corr(returns[right])
    return full, pd.DataFrame(rolling, index=returns.index)


def stationarity(series):
    values = np.asarray(series, dtype=float)
    if values.ndim != 1 or len(values) < 30 or not np.isfinite(values).all() or np.ptp(values) == 0:
        raise ValueError(
            "Supply at least 30 finite, nonconstant, consecutive session observations."
        )
    adf = adfuller(values, regression="c", autolag="AIC", result_object=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stat, p, lag, _ = kpss(values, regression="c", nlags="auto", result_object=False)
    bound = ""
    if caught:
        if p == 0.1:
            bound = ">="
        elif p == 0.01:
            bound = "<="
    return [
        {"test": "ADF", "statistic": adf[0], "p": adf[1], "p_bound": "", "lags": adf[2]},
        {"test": "KPSS", "statistic": stat, "p": p, "p_bound": bound, "lags": lag},
    ]


def dependence(series, lags=20):
    values = series.to_numpy()
    return pd.DataFrame(
        {
            "return ACF": acf(values, nlags=lags, fft=True),
            "return PACF": pacf(values, nlags=lags, method="ywm"),
            "squared-return ACF": acf(values**2, nlags=lags, fft=True),
        },
        index=pd.RangeIndex(lags + 1, name="lag"),
    ).iloc[1:]
