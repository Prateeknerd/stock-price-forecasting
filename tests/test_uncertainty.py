"""Synthetic calibration, scoring, artifact integrity and tree SHAP tests."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

from src.boosting.models import ForecastModel
from src.explainability.trees import explain
from src.uncertainty.calibration import quantile_radius, radius_at
from src.uncertainty.intervals import add_interval, interval_scores, validation_intervals


def test_order_statistic_and_strict_maturity():
    assert quantile_radius([1, 2, 3, 4], 0.8) == 4
    assert quantile_radius([1, 2, 3, 4], 0.5) == 3
    dates = pd.date_range("2024-01-01", periods=5)
    history = pd.DataFrame(
        {
            "trading_date": dates,
            "maturity": dates + pd.Timedelta(days=2),
            "actual_return": [1.0, 2.0, 3.0, 4.0, 5.0],
            "predicted_return": 0.0,
        }
    )
    value, count = radius_at(history, dates[3], 0.5, window=500, minimum=1)
    assert count == 1 and value == 1
    modified = history.copy()
    modified.loc[modified.maturity >= dates[3], "actual_return"] = 1000
    assert radius_at(modified, dates[3], 0.5, minimum=1) == (value, count)
    assert np.isnan(radius_at(history, dates[3], 0.9, minimum=2)[0])
    with pytest.raises(ValueError):
        quantile_radius([1, -1], 0.9)


def test_interval_order_price_conversion_and_winkler():
    frame = pd.DataFrame(
        {
            "predicted_return": [0.0, 0.0, 0.0],
            "actual_return": [0.0, -2.0, 2.0],
            "origin_price": [100.0] * 3,
        }
    )
    interval = add_interval(frame, 1.0, 0.9, 80)
    np.testing.assert_allclose(interval.lower_price, 100 * np.exp(-1))
    np.testing.assert_allclose(interval.upper_price, 100 * np.exp(1))
    result = interval_scores(interval)
    assert result.covered.tolist() == [True, False, False]
    np.testing.assert_allclose(result.winkler_score, [2, 22, 22])
    bad = interval.copy()
    bad["lower_return"] = 2
    with pytest.raises(ValueError, match="reversed"):
        interval_scores(bad)


def test_rolling_intervals_ignore_unavailable_future():
    dates = pd.bdate_range("2022-01-03", periods=100)
    history = (
        pd.DataFrame(
            {
                "ticker": "AAPL",
                "horizon": 5,
                "model": "zero",
                "trading_date": dates,
                "maturity": pd.Series(dates).shift(-5),
                "actual_return": np.linspace(-0.1, 0.1, 100),
                "predicted_return": 0.0,
                "origin_price": 100.0,
            }
        )
        .dropna()
        .reset_index(drop=True)
    )
    before = validation_intervals(history)
    changed = history.copy()
    cutoff = dates[85]
    changed.loc[changed.maturity >= cutoff, "actual_return"] += 100
    after = validation_intervals(changed)
    early = before.trading_date <= cutoff
    compare = after.trading_date <= cutoff
    np.testing.assert_allclose(
        before.loc[early, "lower_return"], after.loc[compare, "lower_return"]
    )
    assert before.calibration_count.min() >= 60


@pytest.mark.parametrize("family", ["xgboost", "lightgbm"])
def test_shap_additivity_and_order(family):
    rng = np.random.default_rng(4)
    x = pd.DataFrame(rng.normal(size=(80, 3)), columns=["a", "b", "c"])
    y = x.a * 0.2 + x.b * 0.1
    if family == "xgboost":
        tree = XGBRegressor(n_estimators=8, max_depth=2, n_jobs=1, random_state=42)
    else:
        tree = LGBMRegressor(
            n_estimators=8,
            max_depth=2,
            num_leaves=4,
            min_child_samples=5,
            n_jobs=1,
            random_state=42,
            verbosity=-1,
        )
    tree.fit(x, y)
    model = ForecastModel(tree, ["a", "b", "c"], {})
    values, base, predicted, errors = explain(model, x.iloc[:10])
    assert values.shape == (10, 3)
    np.testing.assert_allclose(values.sum(axis=1) + base, predicted, atol=1e-6)
    assert errors.max() < 1e-6
    with pytest.raises(ValueError, match="ordering"):
        explain(model, x[["b", "a", "c"]])


def test_extension_aware_integrity_detects_model_tampering(tmp_path, monkeypatch):
    import src.uncertainty.integrity as integrity

    root = tmp_path
    final = root / "data/final"
    (final / "models").mkdir(parents=True)
    (root / "data/baselines").mkdir(parents=True)
    (root / "data/snapshots/synthetic").mkdir(parents=True)
    (root / "data/snapshots/synthetic/bars.parquet").write_bytes(b"snapshot")
    (final / "training.json").write_text("{}")
    (root / "data/baselines/features.json").write_text('["a"]')
    (final / "models/a.joblib").write_bytes(b"model")
    (final / "test_forecasts.parquet").write_bytes(b"point forecasts")
    (final / "test_complete").write_text(integrity.digest(final / "test_forecasts.parquet"))
    prior = b'[project]\nrequires-python=">=3.13"\ndependencies=["numpy"]\n[tool.uv.sources]\n'
    (root / "pyproject.toml").write_bytes(prior)
    old_lock = b"old lock"
    manifest = {
        "code_sha256": {
            "pyproject.toml": hashlib.sha256(prior).hexdigest(),
            "uv.lock": hashlib.sha256(old_lock).hexdigest(),
        },
        "packages": {},
        "snapshot": "synthetic",
        "snapshot_sha256": integrity.digest(root / "data/snapshots/synthetic/bars.parquet"),
        "training_json_sha256": integrity.digest(final / "training.json"),
        "features_sha256": integrity.digest(root / "data/baselines/features.json"),
        "artifacts_sha256": {"a": integrity.digest(final / "models/a.joblib")},
        "models": {"a": {"file": "a.joblib"}},
    }
    path = final / "manifest.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(integrity, "MANIFEST_SHA256", integrity.digest(path))
    (final / "test_started").write_text(integrity.MANIFEST_SHA256)
    (final / "test_metrics.parquet").write_bytes(b"metrics")
    (final / "forecast_ready").write_text(
        json.dumps(
            {
                name: integrity.digest(final / name)
                for name in ("test_forecasts.parquet", "test_metrics.parquet")
            }
        )
    )
    monkeypatch.setattr(
        integrity, "prior_file", lambda r, n: prior if n == "pyproject.toml" else old_lock
    )
    integrity.verify(root)
    (final / "models/a.joblib").write_bytes(b"changed")
    with pytest.raises(ValueError, match="model changed"):
        integrity.verify(root)


def test_freeze_hashes_and_single_supplementary_evaluation(tmp_path, monkeypatch):
    import src.uncertainty.calibration as calibration
    import src.uncertainty.intervals as intervals

    dates = pd.bdate_range("2024-01-02", periods=100)
    history = pd.DataFrame(
        {
            "ticker": "AAPL",
            "horizon": 1,
            "model": "zero",
            "trading_date": dates,
            "maturity": dates + pd.Timedelta(days=1),
            "actual_return": np.linspace(-0.1, 0.1, 100),
            "predicted_return": 0.0,
            "origin_price": 100.0,
        }
    )
    source = tmp_path / "historical.bin"
    source.write_bytes(b"private synthetic input")
    (tmp_path / "pyproject.toml").write_text("synthetic config")
    (tmp_path / "uv.lock").write_text("synthetic lock")
    explanations = tmp_path / "data/explainability"
    explanations.mkdir(parents=True)
    for name in ("observations.parquet", "contributions.parquet", "metadata.json"):
        (explanations / name).write_bytes(b"synthetic explanation")
    monkeypatch.setattr(calibration, "verify", lambda root: {"snapshot": "synthetic"})
    monkeypatch.setattr(
        calibration,
        "historical_inputs",
        lambda root: (history, {"historical.bin": calibration.digest(source)}),
    )
    calibration.freeze_calibration(tmp_path)
    spec = calibration.verify_calibration(tmp_path)
    assert spec["calibration_sha256"] == calibration.digest(
        tmp_path / "data/uncertainty/calibration.parquet"
    )
    with pytest.raises(FileExistsError):
        calibration.freeze_calibration(tmp_path)
    testdir = tmp_path / "data/final"
    testdir.mkdir(parents=True)
    forecast = pd.DataFrame(
        {
            "ticker": ["AAPL"],
            "horizon": [1],
            "model": ["zero"],
            "trading_date": pd.to_datetime(["2025-01-02"]),
            "maturity": pd.to_datetime(["2025-01-03"]),
            "actual_return": [0.01],
            "predicted_return": [0.0],
            "origin_price": [100.0],
        }
    )
    forecast.to_parquet(testdir / "test_forecasts.parquet")
    monkeypatch.setattr(intervals, "verify_calibration", lambda root: spec)
    output = intervals.generate_supplementary(tmp_path)
    assert len(pd.read_parquet(output)) == 3
    with pytest.raises(FileExistsError):
        intervals.generate_supplementary(tmp_path)
    source.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="input changed"):
        calibration.verify_calibration(tmp_path)
