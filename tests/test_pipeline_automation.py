"""Offline tests for incremental ingestion and frozen forecast orchestration."""

import json
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import pytest

from marketdata.alpaca import DataError, get_page
from marketdata.archive import digest
from marketdata.validation import validated_rows
from src.baselines.models import feature_list
from src.features.pipeline import assemble
from src.pipeline import automation as pipeline


def payload(day, price=100.0):
    stamp = datetime.combine(day, datetime.min.time(), ZoneInfo("America/New_York"))
    return {
        "t": stamp.isoformat(),
        "o": price,
        "h": price + 1,
        "l": price - 1,
        "c": price,
        "v": 1000,
    }


def test_incremental_overlap_dedup_and_unresolved_actions(tmp_path):
    first, second = date(2025, 1, 2), date(2025, 1, 3)
    cal = pipeline.calendar_for(first, second)
    previous = []
    for ticker in pipeline.UNIVERSE:
        previous.extend(
            validated_rows(ticker, [payload(first)], [payload(first)], cal, first, first)
        )

    def fetch(root, ticker, start, end, refresh):
        assert (start, end, refresh) == (first, second, False)
        bars = [payload(first), payload(second, 101)]
        return {"raw": bars, "all": bars, "actions": []}, [
            {"sha256": ticker + str(i)} for i in range(3)
        ]

    updated, sources = pipeline.update_bars(pd.DataFrame(previous), second, tmp_path, inputs=fetch)
    assert len(updated) == 6 and len(sources) == 9
    assert sum(source["records"] for source in sources) == 12
    assert not updated.duplicated(["ticker", "trading_date"]).any()
    same, no_sources = pipeline.update_bars(updated, second, tmp_path, inputs=fetch)
    assert len(same) == 6 and no_sources == []
    with pytest.raises(DataError, match="Corporate action"):
        pipeline.verify_actions(previous[0], [previous[0]], [{"action_type": "cash_dividends"}])
    revised = dict(previous[0], adj_close=90.0)
    with pytest.raises(DataError, match="overlap revised"):
        pipeline.verify_actions(previous[0], [revised], [])


def test_snapshot_immutable_and_detects_tampering(tmp_path):
    day = date(2025, 1, 2)
    cal = pipeline.calendar_for(day, day)
    rows = validated_rows("AAPL", [payload(day)], [payload(day)], cal, day, day)
    frame = pd.DataFrame(rows)
    first, meta = pipeline.snapshot(tmp_path, frame, [], "parent")
    second, _ = pipeline.snapshot(tmp_path, frame, [], "parent")
    assert first == second and digest(first / "bars.parquet") == meta["bars_sha256"]
    changed = frame.copy()
    changed.loc[0, "close"] += 0.1
    other, _ = pipeline.snapshot(tmp_path, changed, [], "parent")
    assert first != other
    (first / "bars.parquet").write_bytes(b"tampered")
    with pytest.raises(DataError, match="Snapshot verification"):
        pipeline.snapshot(tmp_path, frame, [], "parent")


def test_schedule_holidays_early_close_and_dst():
    with pytest.raises(ValueError, match="not an XNYS session"):
        pipeline.validate_schedule("2025-12-25", datetime(2025, 12, 26, tzinfo=UTC))
    with pytest.raises(ValueError, match="has not closed"):
        pipeline.validate_schedule("2025-11-28", datetime(2025, 11, 28, 18, 20, tzinfo=UTC))
    pipeline.validate_schedule("2025-11-28", datetime(2025, 11, 28, 18, 31, tzinfo=UTC))
    with pytest.raises(ValueError, match="has not closed"):
        pipeline.validate_schedule("2025-07-01", datetime(2025, 7, 1, 20, 20, tzinfo=UTC))
    pipeline.validate_schedule("2025-07-01", datetime(2025, 7, 1, 20, 31, tzinfo=UTC))


def test_transient_retry_and_permanent_failure():
    responses = iter([(429, {"retry-after": "0"}, b""), (200, {}, b"{}")])
    attempts = []

    def request(*args):
        attempts.append(1)
        return next(responses)

    assert get_page("/test", {}, request=request, sleep=lambda _: None) == {}
    assert len(attempts) == 2
    with pytest.raises(DataError, match="HTTP 401"):
        get_page("/test", {}, request=lambda *args: (401, {}, b"secret"), sleep=lambda _: None)


def test_features_ignore_future_rows(tmp_path, monkeypatch):
    cal = pipeline.calendar_for("2024-01-02", "2024-12-31")
    days = cal.sessions_in_range("2024-01-02", "2024-08-30")
    rng = np.random.default_rng(8)
    rows = []
    for ticker in pipeline.UNIVERSE:
        price = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days))))
        for day, value in zip(days, price, strict=True):
            rows.append(
                {
                    "ticker": ticker,
                    "trading_date": day,
                    "adj_close": value,
                    "adj_high": value * 1.01,
                    "adj_low": value * 0.99,
                    "adj_volume": 1000 + int(day.day),
                }
            )
    bars = pd.DataFrame(rows)
    origin = days[-5]
    truncated = bars[bars.trading_date <= origin]
    priceframe = truncated.rename(
        columns={"adj_close": "close", "adj_high": "high", "adj_low": "low", "adj_volume": "volume"}
    )
    features, _ = assemble(
        priceframe, days[days <= origin], end_exclusive=origin + pd.Timedelta(days=1)
    )
    names = feature_list(features)
    target = tmp_path / "data/baselines/features.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(names))
    corrected = pd.DataFrame(
        {
            "ticker": pd.Series(dtype=str),
            "trading_date": pd.Series(dtype="datetime64[ns]"),
            "analysis_close": pd.Series(dtype=float),
        }
    )
    monkeypatch.setattr(pipeline, "build_training", lambda root: (corrected, {}, None))
    before, _, _ = pipeline.features_for(tmp_path, bars, origin)
    altered = bars.copy()
    altered.loc[altered.trading_date > origin, ["adj_close", "adj_high", "adj_low"]] *= 100
    after, _, _ = pipeline.features_for(tmp_path, altered, origin)
    pd.testing.assert_frame_equal(before, after)


def test_forecast_model_integrity_and_intervals(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "FAMILIES", ("zero",))
    monkeypatch.setattr(pipeline, "HORIZONS", (1,))
    days = pd.bdate_range("2024-01-02", periods=30)
    panel = pd.DataFrame(
        {"ticker": "AAPL", "trading_date": days, "close": 100.0, "x": np.arange(30.0)}
    )
    model = tmp_path / "data/final/models/zero.joblib"
    model.parent.mkdir(parents=True)
    joblib.dump({"constant": 0.01}, model)
    key = "zero_AAPL_1"
    manifest = {"models": {key: {"file": model.name}}, "artifacts_sha256": {key: digest(model)}}
    calibration = tmp_path / "data/uncertainty/calibration.parquet"
    calibration.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "ticker": ["AAPL"] * 3,
            "horizon": [1] * 3,
            "model": ["zero"] * 3,
            "level": [0.8, 0.9, 0.95],
            "radius": [0.02, 0.03, 0.04],
        }
    ).to_parquet(calibration)
    cal = pipeline.calendar_for(days[-1], days[-1])
    result = pipeline.forecasts(tmp_path, panel, ["x"], cal, days[-1], ("AAPL",), manifest)
    assert len(result) == 3 and (result.maturity > result.origin).all()
    np.testing.assert_allclose(result.predicted_price, 100 * np.exp(0.01))
    assert (result.lower_return < result.predicted_return).all()
    with pytest.raises(ValueError, match="Unsupported"):
        pipeline.forecasts(tmp_path, panel, ["x"], cal, days[-1], ("TSLA",), manifest)
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        pipeline.forecasts(tmp_path, panel, ["x"], cal, days[-1], ("AAPL",), manifest)


def test_run_idempotency_and_corrupt_forecast_recovery(tmp_path, monkeypatch):
    day = date(2025, 1, 2)
    cal = pipeline.calendar_for(day, day)
    rows = []
    for ticker in pipeline.UNIVERSE:
        rows.extend(validated_rows(ticker, [payload(day)], [payload(day)], cal, day, day))
    source = tmp_path / "data/snapshots/frozen/bars.parquet"
    source.parent.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(source, index=False)
    config = tmp_path / "configs/features.toml"
    config.parent.mkdir(parents=True)
    config.write_text("version=1")
    monkeypatch.setattr(
        pipeline, "verify", lambda root: {"snapshot": "frozen", "artifacts_sha256": {}}
    )
    monkeypatch.setattr(pipeline, "verify_calibration", lambda root: {"calibration_sha256": "abc"})
    monkeypatch.setattr(pipeline, "features_for", lambda *args: (None, ["x"], None))
    calls = []

    def fake_forecasts(*args):
        calls.append(1)
        return pd.DataFrame({"ticker": ["AAPL"], "predicted_return": [0.01]})

    monkeypatch.setattr(pipeline, "forecasts", fake_forecasts)
    first = pipeline.run(tmp_path, origin=day)
    assert pipeline.run(tmp_path, origin=day) == first
    assert len(calls) == 1
    info = json.loads((first / "manifest.json").read_text())
    assert info["status"] == "completed" and info["forecast_rows"] == 1
    (first / "forecasts.parquet").write_bytes(b"corrupt")
    with pytest.raises(DataError, match="Existing run failed"):
        pipeline.run(tmp_path, origin=day)
