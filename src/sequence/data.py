"""Chronological lookback windows and training-only scaling."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


@dataclass
class Sequences:
    rows: pd.DataFrame
    windows: np.ndarray
    row_indices: np.ndarray
    feature_values: np.ndarray


def sequences(panel: pd.DataFrame, ticker: str, features: list[str], lookback: int) -> Sequences:
    """Create windows ending at their origin, with each ticker processed independently."""
    if lookback < 1 or len(set(features)) != len(features):
        raise ValueError("Invalid lookback or duplicate features")
    rows = panel[panel.ticker == ticker].sort_values("trading_date").reset_index(drop=True)
    if rows.empty or rows.trading_date.duplicated().any() or rows.ticker.nunique() != 1:
        raise ValueError("Ticker sessions must be present and unique")
    values = rows[features].to_numpy(dtype=float)
    indices = np.arange(lookback - 1, len(rows))
    if not len(indices):
        raise ValueError("Insufficient sessions for lookback")
    windows = np.stack([values[i - lookback + 1 : i + 1] for i in indices])
    complete = np.isfinite(windows).all(axis=(1, 2))
    indices = indices[complete]
    return Sequences(rows.iloc[indices].reset_index(drop=True), windows[complete], indices, values)


def split(rows: pd.DataFrame, horizon: int, first: pd.Timestamp, stop: pd.Timestamp):
    target, maturity = f"target_{horizon}", f"maturity_{horizon}"
    valid = rows[target].notna() & rows[maturity].notna()
    train = valid & (rows.trading_date < first) & (rows[maturity] < first)
    validation = valid & (rows.trading_date >= first) & (rows.trading_date < stop)
    validation &= rows[maturity] < stop
    train_indices = np.flatnonzero(train.to_numpy())
    val_indices = np.flatnonzero(validation.to_numpy())
    if not len(train_indices) or not len(val_indices):
        raise ValueError("Empty chronological training or validation set")
    return train_indices, val_indices


def fit_scaler(samples: Sequences, training: np.ndarray) -> StandardScaler:
    """Fit on unique historical feature rows occurring in eligible training windows."""
    lookback = samples.windows.shape[1]
    origins = samples.row_indices[training]
    used = np.unique(np.concatenate([np.arange(i - lookback + 1, i + 1) for i in origins]))
    values = samples.feature_values[used]
    if not np.isfinite(values).all():
        raise ValueError("Training windows contain invalid predictors")
    return StandardScaler().fit(values)


def scale_windows(windows: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    shape = windows.shape
    if len(shape) != 3 or shape[2] != scaler.n_features_in_:
        raise ValueError("Invalid sequence dimensions")
    result = scaler.transform(windows.reshape(-1, shape[2])).reshape(shape)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite scaled predictors")
    return result.astype(np.float32)
