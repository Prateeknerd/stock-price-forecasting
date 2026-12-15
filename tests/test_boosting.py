"""Lightweight deterministic tests for tree models and forecast alignment."""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.baselines.models import metrics, split_fold
from src.boosting.models import CONFIGS, ForecastModel, estimator
from src.boosting.run import assert_alignment


@pytest.fixture
def toy():
    dates = pd.bdate_range("2021-01-01", "2023-12-29")
    i = np.arange(len(dates), dtype=float)
    result = pd.DataFrame(
        {
            "ticker": "SYN",
            "trading_date": dates,
            "close": 100 + i / 100,
            "x": np.sin(i / 20),
            "y": np.cos(i / 30),
        }
    )
    for h in (1, 5, 20):
        result[f"target_{h}"] = 0.01 * np.sin(i / 20)
        result[f"maturity_{h}"] = pd.Series(dates).shift(-h)
    return result


@pytest.mark.parametrize("family", ["xgboost", "lightgbm"])
def test_fit_persistence_missing_and_order(family, toy, tmp_path):
    train, valid = split_fold(toy, "SYN", 5, 2022, ["x", "y"])
    config = CONFIGS[family][0] | {"n_estimators": 5}
    model = estimator(family, config)
    training = train[["x", "y"]].copy()
    training.iloc[1, 0] = np.nan
    model.fit(training, train.target_5)
    wrapper = ForecastModel(model, ["x", "y"], {"family": family, "horizon": 5})
    estimates = wrapper.predict(valid[["x", "y"]])
    assert estimates.shape == (len(valid),) and np.isfinite(estimates).all()
    path = tmp_path / "model.joblib"
    joblib.dump(wrapper, path)
    loaded = joblib.load(path)
    assert loaded.metadata["horizon"] == 5
    np.testing.assert_allclose(loaded.predict(valid[["x", "y"]]), estimates)
    with pytest.raises(ValueError, match="order"):
        loaded.predict(valid[["y", "x"]])
    with pytest.raises(ValueError, match="Infinite"):
        wrapper.predict(valid[["x", "y"]].assign(x=np.inf))
    again = estimator(family, config).fit(training, train.target_5)
    np.testing.assert_allclose(again.predict(valid[["x", "y"]]), estimates)


def test_alignment_rejects_changed_origins_and_outcomes(toy):
    _, valid = split_fold(toy, "SYN", 20, 2022, ["x", "y"])
    reference = valid[["ticker", "trading_date", "maturity_20"]].copy()
    reference = reference.rename(columns={"maturity_20": "maturity"})
    reference["horizon"] = 20
    reference["model"] = "zero"
    reference["actual_return"] = valid.target_20
    reference["predicted_return"] = 0.0
    reference["origin_price"] = valid.close
    reference["actual_price"] = valid.close * np.exp(valid.target_20)
    reference["predicted_price"] = valid.close
    assert assert_alignment(valid, reference, "SYN", 20, 2022) == pytest.approx(
        metrics(reference)["return_mae"]
    )
    altered = reference.copy()
    altered.iloc[0, altered.columns.get_loc("actual_return")] += 1
    with pytest.raises(AssertionError):
        assert_alignment(valid, altered, "SYN", 20, 2022)
    altered = reference.iloc[1:].copy()
    with pytest.raises(ValueError, match="count"):
        assert_alignment(valid, altered, "SYN", 20, 2022)


def test_future_changes_do_not_change_training(toy):
    train, valid = split_fold(toy, "SYN", 20, 2022, ["x", "y"])
    assert train.maturity_20.max() < valid.trading_date.min()
    altered = toy.copy()
    altered.loc[altered.trading_date >= valid.trading_date.min(), ["x", "y", "target_20"]] += 100
    new_train, _ = split_fold(altered, "SYN", 20, 2022, ["x", "y"])
    pd.testing.assert_frame_equal(train, new_train)
