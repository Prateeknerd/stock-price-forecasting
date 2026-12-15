"""Direct log-return targets indexed by exchange sessions and forecast origin."""

import numpy as np
import pandas as pd


def targets(
    close: pd.Series, horizons: tuple[int, ...], end_exclusive: pd.Timestamp
) -> pd.DataFrame:
    """Create labels only when the future session lies strictly inside the period.

    The index must contain every expected exchange session in chronological order.
    Missing prices remain missing and no later row is substituted for them.
    """
    if close.index.has_duplicates or not close.index.is_monotonic_increasing:
        raise ValueError("Session index must be ordered and unique")
    if not isinstance(close.index, pd.DatetimeIndex):
        raise ValueError("Expected a DatetimeIndex")
    if any(not isinstance(h, int) or h <= 0 for h in horizons) or len(set(horizons)) != len(
        horizons
    ):
        raise ValueError("Horizons must be distinct positive integers")
    values = close.astype(float)
    if ((values <= 0) | np.isinf(values)).any():
        raise ValueError("Prices must be positive and finite when present")
    dates = pd.Series(close.index, index=close.index)
    result = pd.DataFrame(index=close.index)
    for h in horizons:
        future = values.shift(-h)
        maturity = dates.shift(-h)
        complete = values.notna().rolling(h + 1, min_periods=h + 1).sum().shift(-h).eq(h + 1)
        result[f"target_{h}"] = np.log(future / values).where((maturity < end_exclusive) & complete)
    return result
