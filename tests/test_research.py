from datetime import date

import numpy as np
import pandas as pd
import pytest

from research.statistics import correlations, deepest_drawdown, describe_path, stationarity
from research.training import reconcile, training_rows


def test_returns_drawdown_and_volatility():
    levels = pd.Series([100.0, 110.0, 88.0, 110.0], index=pd.date_range("2020-01-01", periods=4))
    result = describe_path(levels)
    assert result.simple.iloc[1] == pytest.approx(0.1)
    assert result.log.iloc[2] == pytest.approx(np.log(0.8))
    assert result.cumulative.iloc[-1] == pytest.approx(0.1)
    assert deepest_drawdown(levels)["depth"] == pytest.approx(-0.2)
    long = pd.Series(np.exp(np.arange(25) * 0.01), index=pd.date_range("2020-01-01", periods=25))
    assert describe_path(long).vol20.iloc[-1] == pytest.approx(0, abs=1e-12)


def test_correlations_and_stationarity_validation():
    data = pd.DataFrame({"A": range(65), "B": range(65)})
    matrix, rolling = correlations(data)
    assert matrix.loc["A", "B"] == pytest.approx(1)
    assert rolling.iloc[-1, 0] == pytest.approx(1)
    with pytest.raises(ValueError):
        stationarity(np.ones(50))


def test_training_boundary():
    with pytest.raises(ValueError, match="2016"):
        training_rows("unused", date(2016, 1, 1), date(2025, 1, 1))


def test_correction_requires_absent_action():
    dates = pd.date_range("2016-03-10", periods=12)
    frame = pd.DataFrame(
        {"ticker": "SPY", "trading_date": dates, "close": 100.0, "adj_close": 100.0}
    )
    event = [{"ex_date": date(2016, 3, 18), "usd": 1.0}]
    corrected, evidence = reconcile(frame, event, {})
    assert evidence[0]["prior_level_multiplier"] == pytest.approx(0.99)
    assert corrected.loc[0, "adj_close"] == 100
    assert corrected.loc[0, "analysis_close"] == pytest.approx(99)
    with pytest.raises(ValueError):
        reconcile(frame, event, {"2016-03-18": 1.0})
