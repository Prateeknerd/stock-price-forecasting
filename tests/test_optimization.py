"""Offline tests for the bounded inner-fold search."""

import joblib
import numpy as np
import optuna
import pandas as pd
import pytest

from src.boosting.models import ForecastModel
from src.optimization.search import (
    BASE_PARAMS,
    SEED,
    estimator,
    evaluate,
    inner_folds,
    suggest,
)


@pytest.fixture
def panel():
    dates = pd.bdate_range("2016-01-01", "2023-12-29")
    frames = []
    for ticker, offset in (("AAPL", 0), ("MSFT", 1)):
        t = np.arange(len(dates), dtype=float)
        frame = pd.DataFrame(
            {"ticker": ticker, "trading_date": dates, "x": np.sin(t / 12) + offset, "z": t / len(t)}
        )
        for h in (1, 5, 20):
            frame[f"target_{h}"] = (np.sin(t / 10) + offset) / 100
            frame[f"maturity_{h}"] = pd.Series(dates).shift(-h)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("family", ["xgboost", "lightgbm"])
def test_search_space_and_reproducible_trials(family):
    def sample():
        study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=SEED))
        study.enqueue_trial(BASE_PARAMS[family])
        study.optimize(lambda trial: float(suggest(trial, family)["n_estimators"]), n_trials=4)
        return [trial.params for trial in study.trials]

    first, second = sample(), sample()
    assert first == second and first[0] == BASE_PARAMS[family]
    for config in first:
        assert 60 <= config["n_estimators"] <= 180
        assert 0.01 <= config["learning_rate"] <= 0.08
        assert 0.7 <= config["subsample"] <= 1
        assert 0.7 <= config["colsample_bytree"] <= 1
        if family == "xgboost":
            assert config["max_depth"] in (2, 3)
        else:
            assert config["structure"] in ("d2_l4", "d3_l8")


def test_inner_folds_purged_and_future_isolated(panel):
    folds = inner_folds(panel, ["x", "z"])
    assert len(folds) == 18
    changed = panel.copy()
    changed.loc[changed.trading_date >= "2022-01-01", ["x", "z", "target_20"]] += 100
    crossing = (changed.trading_date < "2022-01-01") & (changed.maturity_20 >= "2022-01-01")
    changed.loc[crossing, "target_20"] += 100
    other = inner_folds(changed, ["x", "z"])
    for (ticker, h, year, train, validation), (_, _, _, t2, v2) in zip(folds, other, strict=True):
        assert train[f"maturity_{h}"].max() < validation.trading_date.min()
        assert validation[f"maturity_{h}"].max() < pd.Timestamp(year + 1, 1, 1)
        assert train.ticker.eq(ticker).all()
        relevant = ["ticker", "trading_date", "x", "z", f"target_{h}", f"maturity_{h}"]
        pd.testing.assert_frame_equal(train[relevant], t2[relevant])
        pd.testing.assert_frame_equal(validation[relevant], v2[relevant])


def test_objective_is_equal_cell_mean(panel, monkeypatch):
    class Constant:
        def fit(self, x, y):
            return self

        def predict(self, x):
            return np.zeros(len(x))

    monkeypatch.setattr("src.optimization.search.estimator", lambda *args: Constant())
    folds = inner_folds(panel, ["x", "z"])
    score, cells = evaluate({}, "xgboost", folds, ["x", "z"])
    assert len(cells) == 18
    assert score == pytest.approx(np.mean([c["mae"] for c in cells]))
    assert cells[0]["mae"] == pytest.approx(abs(folds[0][4].target_1).mean())


@pytest.mark.parametrize("family", ["xgboost", "lightgbm"])
def test_model_persistence_and_order(panel, family, tmp_path):
    data = panel[panel.ticker == "AAPL"].head(80)
    model = estimator(family, BASE_PARAMS[family] | {"n_estimators": 10})
    model.fit(data[["x", "z"]], data.target_1)
    wrapper = ForecastModel(model, ["x", "z"], {"family": family})
    path = tmp_path / "model.joblib"
    joblib.dump(wrapper, path)
    np.testing.assert_allclose(
        wrapper.predict(data[["x", "z"]]), joblib.load(path).predict(data[["x", "z"]])
    )
    with pytest.raises(ValueError, match="order"):
        wrapper.predict(data[["z", "x"]])
