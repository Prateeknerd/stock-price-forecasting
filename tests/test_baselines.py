"""Synthetic tests for chronological forecasting and fitted preprocessing."""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.baselines.models import feature_list, metrics, predictions, ridge, split_fold


@pytest.fixture
def panel():
    dates = pd.bdate_range("2020-01-01", "2025-01-31")
    rows = []
    for ticker, offset in (("AAPL", 1.0), ("MSFT", 1000.0)):
        x = np.arange(len(dates), dtype=float)
        frame = pd.DataFrame(
            {
                "ticker": ticker,
                "trading_date": dates,
                "close": 100 + x,
                "return_0": 0.001,
                "signal": x + offset,
                "volatility_20": 0.2,
                "return_mean_5": x,
                "relative_return_20": x,
            }
        )
        for h in (1, 5, 20):
            frame[f"target_{h}"] = h * 0.001 + x * 1e-7
            frame[f"maturity_{h}"] = pd.Series(dates).shift(-h)
        rows.append(frame)
    return pd.concat(rows, ignore_index=True)


@pytest.mark.parametrize("horizon", [1, 5, 20])
@pytest.mark.parametrize("year", [2022, 2024])
def test_fold_purges_and_matures_inside_year(panel, horizon, year):
    features = feature_list(panel)
    train, validation = split_fold(panel, "AAPL", horizon, year, features)
    first = validation.trading_date.min()
    assert train[f"maturity_{horizon}"].max() < first
    assert validation[f"maturity_{horizon}"].max() < pd.Timestamp(year + 1, 1, 1)
    assert train.ticker.eq("AAPL").all()
    assert "return_mean_5" not in features and "relative_return_20" not in features
    assert not any(c.startswith(("target_", "maturity_")) for c in features)


def test_ridge_uses_training_scaler_and_roundtrips(panel, tmp_path):
    features = feature_list(panel)
    train, valid = split_fold(panel, "AAPL", 5, 2022, features)
    out = predictions(train, valid, 5, features, 10)
    model = out["ridge"][1]
    assert model["scale"].mean_[features.index("signal")] == pytest.approx(train.signal.mean())
    assert not np.isclose(model["scale"].mean_[features.index("signal")], valid.signal.mean())
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    np.testing.assert_allclose(
        model.predict(valid[features]), joblib.load(path).predict(valid[features])
    )
    changed = panel.copy()
    changed.loc[changed.trading_date >= valid.trading_date.min(), "signal"] += 1e6
    changed_train, _ = split_fold(changed, "AAPL", 5, 2022, features)
    m2 = ridge(10).fit(changed_train[features], changed_train.target_5)
    np.testing.assert_allclose(model["ridge"].coef_, m2["ridge"].coef_)
    assert out["mean"][0].predicted_return.iloc[0] == pytest.approx(0.005)


def test_metric_definitions():
    frame = pd.DataFrame(
        {
            "actual_return": [0.1, -0.1, 0],
            "predicted_return": [0, 0, 0],
            "actual_price": [110, 90, 100],
            "predicted_price": [100, 100, 100],
        }
    )
    result = metrics(frame)
    assert result["return_mae"] == pytest.approx(0.2 / 3)
    assert result["return_rmse"] == pytest.approx(np.sqrt(0.02 / 3))
    assert result["price_mae"] == pytest.approx(20 / 3)
    assert result["directional_accuracy"] == pytest.approx(1 / 3)
    assert result["flat_predictions"] == 3


def test_forecasts_reproduce_and_keep_order(panel):
    features = feature_list(panel)
    train, valid = split_fold(panel, "MSFT", 20, 2023, features)
    first = predictions(train, valid, 20, features, 1000)
    second = predictions(train, valid, 20, features, 1000)
    np.testing.assert_allclose(
        first["ridge"][0].predicted_return, second["ridge"][0].predicted_return
    )
    assert first["ridge"][1].feature_names_in_.tolist() == features
    assert first["ridge"][0].trading_date.is_monotonic_increasing
