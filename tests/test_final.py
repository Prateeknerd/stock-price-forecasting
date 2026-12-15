"""Synthetic tests for the frozen final-evaluation contract."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.final.forecast import records_for
from src.final.statistics import block_interval, comparisons
from src.final.training import eligible


def test_synthetic_report_end_to_end(tmp_path, monkeypatch):
    from src.final.report import render

    families = (
        "zero",
        "mean",
        "ridge",
        "xgboost",
        "lightgbm",
        "optimized_xgboost",
        "optimized_lightgbm",
        "lstm",
    )
    pieces = []
    for year in (2022, 2023, 2024, 2025):
        dates = pd.bdate_range(f"{year}-01-01", periods=70)
        values = np.sin(np.arange(70) / 8) * 0.01
        for ticker in ("AAPL", "MSFT"):
            for h in (1, 5, 20):
                for model in families:
                    prediction = np.zeros(70) if model == "zero" else np.full(70, 0.001)
                    pieces.append(
                        pd.DataFrame(
                            {
                                "ticker": ticker,
                                "trading_date": dates,
                                "maturity": dates + pd.Timedelta(days=1),
                                "horizon": h,
                                "model": model,
                                "actual_return": values,
                                "predicted_return": prediction,
                                "actual_price": 100 * np.exp(values),
                                "predicted_price": 100 * np.exp(prediction),
                                "origin_price": 100.0,
                                "error": prediction - values,
                                "period": "test" if year == 2025 else "validation",
                                "volatility_20": 0.1 + (np.arange(70) % 20) * 0.01,
                            }
                        )
                    )
    data = pd.concat(pieces, ignore_index=True)
    scores = []
    for (ticker, h, model), group in data[data.period == "test"].groupby(
        ["ticker", "horizon", "model"]
    ):
        scores.append(
            {
                "ticker": ticker,
                "horizon": h,
                "model": model,
                "n": len(group),
                "return_mae": 0.1,
                "return_rmse": 0.1,
                "price_mae": 1.0,
                "price_rmse": 1.0,
                "directional_accuracy": 0.5,
                "relative_mae_improvement": 0.01,
            }
        )
    final = tmp_path / "data/final"
    final.mkdir(parents=True)
    (final / "test_complete").write_text("synthetic")
    (final / "manifest.json").write_text(
        json.dumps(
            {
                "snapshot_sha256": "synthetic",
                "volatility_regime": {"per_ticker": {"AAPL": 0.2, "MSFT": 0.2}},
            }
        )
    )
    pd.DataFrame(scores).to_parquet(final / "test_metrics.parquet")
    monkeypatch.setattr("src.final.report.historical", lambda root: data)
    assert render(tmp_path).exists()
    assert len(list((tmp_path / "reports/generated").glob("*.png"))) == 3


def test_tracking_recovers_saved_forecasts_without_evaluation(tmp_path, monkeypatch):
    from marketdata.archive import digest
    from src.final.tracking import track

    final = tmp_path / "data/final"
    (final / "models").mkdir(parents=True)
    (final / "manifest.json").write_text("{}")
    (final / "models/zero.joblib").write_bytes(b"synthetic model")
    forecasts = pd.DataFrame({"model": ["zero"], "ticker": ["AAPL"], "horizon": [1]})
    scores = pd.DataFrame(
        {"model": ["zero"], "ticker": ["AAPL"], "horizon": [1], "return_mae": [0.1], "n": [1]}
    )
    forecasts.to_parquet(final / "test_forecasts.parquet")
    scores.to_parquet(final / "test_metrics.parquet")
    ready = {n: digest(final / n) for n in ("test_forecasts.parquet", "test_metrics.parquet")}
    (final / "forecast_ready").write_text(json.dumps(ready))
    base = tmp_path / "data/baselines/mlflow-artifacts"
    base.mkdir(parents=True)
    manifest = {
        "snapshot": "synthetic",
        "artifacts_sha256": {"zero_AAPL_1": "fake"},
        "models": {"zero_AAPL_1": {"file": "zero.joblib", "parameters": {}}},
    }
    monkeypatch.setattr("src.final.tracking.verify", lambda root: manifest)
    track(tmp_path)
    assert (final / "test_complete").read_text() == ready["test_forecasts.parquet"]
    with pytest.raises(ValueError, match="already complete"):
        track(tmp_path)


def test_final_training_purges_label_maturities():
    frame = pd.DataFrame(
        {
            "ticker": ["AAPL"] * 3,
            "trading_date": pd.to_datetime(["2024-12-02", "2024-12-03", "2024-12-04"]),
            "maturity_20": pd.to_datetime(["2024-12-31", "2025-01-02", "2025-01-03"]),
            "target_20": [0.1, 0.2, 0.3],
            "feature": [1.0, 2.0, 3.0],
        }
    )
    result = eligible(frame, "AAPL", 20, ["feature"])
    assert result.trading_date.tolist() == [pd.Timestamp("2024-12-02")]
    changed = frame.copy()
    changed.loc[1:, "target_20"] = -99
    pd.testing.assert_frame_equal(result, eligible(changed, "AAPL", 20, ["feature"]))


def test_price_conversion_and_order():
    valid = pd.DataFrame(
        {
            "ticker": ["AAPL", "AAPL"],
            "trading_date": pd.to_datetime(["2025-01-02", "2025-01-03"]),
            "maturity_1": pd.to_datetime(["2025-01-03", "2025-01-06"]),
            "target_1": [np.log(1.1), np.log(0.9)],
            "close": [100.0, 200.0],
            "volatility_20": [0.2, 0.3],
        }
    )
    records = records_for(valid, [0.0, np.log(1.05)], 1, "model", "version")
    np.testing.assert_allclose(records.actual_price, [110.0, 180.0])
    np.testing.assert_allclose(records.predicted_price, [100.0, 210.0])
    assert records.trading_date.tolist() == valid.trading_date.tolist()
    assert records.model_version.eq("version").all()
    with pytest.raises(ValueError, match="shape"):
        records_for(valid, [1.0], 1, "model", "version")
    bad = valid.copy()
    bad["maturity_1"] = bad.trading_date
    with pytest.raises(ValueError, match="maturity"):
        records_for(bad, [0.0, 0.0], 1, "model", "version")


def test_bootstrap_is_paired_and_deterministic():
    values = np.full(100, 0.25)
    np.testing.assert_allclose(block_interval(values, 20), [0.25, 0.25])
    np.testing.assert_allclose(block_interval(values, 60), [0.25, 0.25])
    with pytest.raises(ValueError):
        block_interval(values, 101)
    dates = pd.bdate_range("2025-01-01", periods=100)
    raw = pd.DataFrame(
        {
            "ticker": "AAPL",
            "horizon": 20,
            "trading_date": dates,
            "actual_return": 0.1,
            "predicted_return": 0.0,
            "model": "zero",
        }
    )
    other = raw.assign(model="mean", predicted_return=0.05)
    comparison = comparisons(pd.concat([raw, other]))
    np.testing.assert_allclose(comparison.mean_loss_difference, -0.05)
    np.testing.assert_allclose(comparison.lower, -0.05)
    pd.testing.assert_frame_equal(comparison, comparisons(pd.concat([raw, other])))
    with pytest.raises(ValueError, match="origins"):
        comparisons(pd.concat([raw, other.iloc[1:]]))


def test_freeze_detects_changes(tmp_path, monkeypatch):
    import src.final.freeze as freezer

    monkeypatch.setattr(freezer, "SOURCE", "fixture")
    source = tmp_path / "data/snapshots/fixture/bars.parquet"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"synthetic snapshot")
    monkeypatch.setattr(freezer, "SOURCE_SHA", freezer.digest(source))
    monkeypatch.setattr(freezer, "code_files", lambda root: {"code": "fixed"})
    final = tmp_path / "data/final"
    (final / "models").mkdir(parents=True)
    configurations = {}
    for i in range(48):
        name = f"model_{i}.bin"
        (final / "models" / name).write_bytes(str(i).encode())
        configurations[str(i)] = {"file": name}
    (final / "training.json").write_text(json.dumps(configurations))
    base = tmp_path / "data/baselines"
    base.mkdir()
    (base / "features.json").write_text('["x"]')
    pd.DataFrame(
        {
            "model": ["zero"],
            "horizon": [1],
            "ticker": ["AAPL"],
            "maturity": pd.to_datetime(["2024-12-30"]),
            "volatility_20": [0.2],
        }
    ).to_parquet(base / "validation_forecasts.parquet")
    path = freezer.freeze(tmp_path)
    assert Path(path).exists()
    freezer.verify(tmp_path)
    with pytest.raises(FileExistsError):
        freezer.freeze(tmp_path)
    (final / "models/model_0.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact"):
        freezer.verify(tmp_path)
