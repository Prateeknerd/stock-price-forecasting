"""Offline API contract and artifact-integrity tests without private data."""

import asyncio
import json
from urllib.parse import urlencode

import joblib
import pandas as pd
import pytest

from marketdata.archive import digest
from src.api.app import create_app
from src.api.service import ModelManager, Store, Unavailable


def call(app, method, path, *, query=None, body=b"", headers=()):
    messages = []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": urlencode(query or {}).encode(),
        "root_path": "",
        "headers": list(headers),
        "client": ("127.0.0.1", 10000),
        "server": ("127.0.0.1", 8000),
    }
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)

    try:
        asyncio.run(app(scope, receive, send))
    except Exception:
        if not any(m["type"] == "http.response.start" for m in messages):
            raise
    status = next(m["status"] for m in messages if m["type"] == "http.response.start")
    data = b"".join(m.get("body", b"") for m in messages if m["type"] == "http.response.body")
    return status, data


class FakeStore:
    def ready(self):
        return True

    def history(self, *args):
        return {"rows": [{"ticker": args[0]}]}

    indicators = history
    backtest = history

    def model_list(self):
        return {"default": "mean"}

    def compare(self):
        return {"rows": [{"period": "validation"}, {"period": "test_2025_frozen"}]}

    def status(self):
        return {"models_verified": 48, "latest_pipeline_run": None}

    def forecast_origins(self, *args):
        return {"origins": [{"origin": "2025-01-02", "kind": "frozen_2025_historical"}]}

    def explanation_origins(self, *args):
        return {"origins": ["2024-01-02"]}

    def explanation(self, ticker, model, horizon, origin):
        if model != "optimized_xgboost":
            raise Unavailable("No explanation")
        return {"base": 0.01, "prediction": 0.02, "contributions": []}

    def forecast(self, ticker, horizon, model, origin):
        if origin is not None and origin.year < 2022:
            raise Unavailable("No forecast")
        return {
            "ticker": ticker,
            "horizon": horizon,
            "origin": "2025-01-02",
            "model": model,
            "model_version": "x",
            "predicted_return": 0.01,
            "origin_price": 100,
            "predicted_price": 101.005,
            "intervals": [
                {
                    "nominal_coverage": 0.9,
                    "lower_return": -0.01,
                    "upper_return": 0.03,
                    "lower_price": 99,
                    "upper_price": 103,
                }
            ],
            "calibration_sha256": "x",
            "interval_note": "not guaranteed",
            "forecast_kind": "frozen_2025_historical",
            "snapshot": "x",
            "data_through": "2025-01-02",
            "freshness": "not real time",
            "generated_utc": None,
            "historical_generation_time": "unknown",
            "model_load_ms": None,
            "timing": None,
        }


@pytest.fixture
def app():
    return create_app(store=FakeStore())


def test_health_stock_models_and_openapi(app):
    for path in ("/health", "/stocks", "/models", "/models/compare", "/openapi.json", "/docs"):
        status, data = call(app, "GET", path)
        assert status == 200 and data
    assert json.loads(call(app, "GET", "/health")[1])["model_readiness"] == "ready"
    schema = json.loads(call(app, "GET", "/openapi.json")[1])
    assert "/forecast" in schema["paths"] and "ForecastResponse" in schema["components"]["schemas"]


@pytest.mark.parametrize("path", ["/market/history", "/market/indicators"])
def test_market_endpoints_and_validation(app, path):
    good = {"ticker": "AAPL", "start": "2024-01-02", "end": "2024-02-01", "limit": 5}
    assert call(app, "GET", path, query=good)[0] == 200
    spy_status = 200 if path == "/market/history" else 422
    assert call(app, "GET", path, query=good | {"ticker": "SPY"})[0] == spy_status
    assert call(app, "GET", path, query=good | {"limit": 501})[0] == 422
    assert call(app, "GET", path, query=good | {"start": "2025-02-01"})[0] == 422


def test_forecast_backtest_explanation_and_errors(app):
    headers = [(b"content-type", b"application/json")]
    request = {"ticker": "AAPL", "horizon": 5}
    status, data = call(
        app, "POST", "/forecast", body=json.dumps(request).encode(), headers=headers
    )
    assert status == 200 and json.loads(data)["model"] == "mean"
    assert json.loads(data)["intervals"][0]["nominal_coverage"] == 0.9
    assert (
        call(
            app,
            "POST",
            "/forecast",
            body=json.dumps(request | {"horizon": 10}).encode(),
            headers=headers,
        )[0]
        == 422
    )
    assert (
        call(
            app,
            "POST",
            "/forecast",
            body=json.dumps(request | {"origin": "2020-01-01"}).encode(),
            headers=headers,
        )[0]
        == 404
    )
    backtest = {
        "ticker": "AAPL",
        "model": "mean",
        "horizon": 5,
        "start": "2024-01-02",
        "end": "2024-12-31",
    }
    assert call(app, "GET", "/backtest/results", query=backtest)[0] == 200
    explanation = {
        "ticker": "AAPL",
        "model": "optimized_xgboost",
        "horizon": 5,
        "origin": "2024-01-02",
    }
    assert call(app, "GET", "/explainability", query=explanation)[0] == 200
    assert (
        call(
            app,
            "GET",
            "/explainability/origins",
            query={k: v for k, v in explanation.items() if k != "origin"},
        )[0]
        == 200
    )
    assert (
        call(
            app,
            "GET",
            "/forecast/origins",
            query={k: v for k, v in explanation.items() if k != "origin"},
        )[0]
        == 200
    )
    assert call(app, "GET", "/metadata/status")[0] == 200
    assert call(app, "GET", "/explainability", query=explanation | {"model": "mean"})[0] == 404
    assert call(app, "POST", "/market/history")[0] == 405


def test_request_size_cors_and_missing_artifacts(app):
    assert call(app, "POST", "/forecast", headers=[(b"content-length", b"20000")])[0] == 413
    assert (
        call(
            app,
            "POST",
            "/forecast",
            body=b"x" * 20000,
            headers=[(b"content-type", b"application/json")],
        )[0]
        == 413
    )
    with pytest.raises(ValueError, match="Wildcard"):
        create_app(store=FakeStore(), cors_origins=["*"])

    class Broken(FakeStore):
        def ready(self):
            raise OSError("secret internal path")

    broken = create_app(store=Broken())
    assert json.loads(call(broken, "GET", "/health")[1])["model_readiness"] == "unavailable"

    class BrokenData(FakeStore):
        def history(self, *args):
            raise OSError("sensitive local path")

    broken = create_app(store=BrokenData())
    status, data = call(
        broken,
        "GET",
        "/market/history",
        query={"ticker": "AAPL", "start": "2024-01-01", "end": "2024-02-01"},
    )
    assert status == 503 and b"sensitive" not in data


def test_model_cache_revalidates_hash(tmp_path):
    path = tmp_path / "data/final/models/mean.joblib"
    path.parent.mkdir(parents=True)
    joblib.dump({"constant": 0.01}, path)
    key = "mean_AAPL_1"
    manifest = {"models": {key: {"file": path.name}}, "artifacts_sha256": {key: digest(path)}}
    cache = ModelManager(tmp_path)
    assert cache.get(manifest, "AAPL", 1, "mean")[2] is False
    assert cache.get(manifest, "AAPL", 1, "mean")[2] is True
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        cache.get(manifest, "AAPL", 1, "mean")


def test_historical_origin_alignment_and_no_future_calibration(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(store, "verified", lambda: ({"snapshot": "frozen"}, {}))
    empty = pd.DataFrame({"ticker": [], "horizon": [], "model": [], "trading_date": []})
    monkeypatch.setattr(pd, "read_parquet", lambda path: empty)
    forecasts = pd.DataFrame(
        {
            "ticker": ["AAPL"],
            "horizon": [5],
            "model": ["mean"],
            "trading_date": pd.to_datetime(["2024-01-02"]),
            "predicted_return": [0.01],
            "origin_price": [100.0],
            "model_version": ["validation-forecast-sha256:abc"],
        }
    )
    monkeypatch.setattr(store, "validation", lambda spec: forecasts)
    monkeypatch.setattr(store, "pipeline_runs", lambda *args: [])
    result = store.forecast("AAPL", 5, "mean", pd.Timestamp("2024-01-02").date())
    assert result["forecast_kind"] == "historical_validation"
    assert result["intervals"] == [] and result["calibration_sha256"] is None
    with pytest.raises(Unavailable):
        store.forecast("AAPL", 1, "mean", pd.Timestamp("2024-01-02").date())


def test_metadata_and_origin_endpoints_from_verified_fixtures(tmp_path, monkeypatch):
    store = Store(tmp_path)
    manifest = {"snapshot": "frozen", "snapshot_sha256": "hash", "artifacts_sha256": {"a": "b"}}
    monkeypatch.setattr(store, "verified", lambda: (manifest, {}))
    bars = tmp_path / "bars.parquet"
    pd.DataFrame(
        {
            "ticker": ["AAPL", "AAPL", "SPY"],
            "trading_date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-02"]),
        }
    ).to_parquet(bars)
    monkeypatch.setattr(store, "snapshot", lambda _: (bars, "frozen"))
    monkeypatch.setattr(store, "pipeline_runs", lambda *args: [])
    status = store.status()
    assert status["models_verified"] == 1 and status["latest_pipeline_run"] is None
    assert status["coverage"][0]["sessions"] == 2
    observations = pd.DataFrame(
        {
            "ticker": ["AAPL"],
            "model": ["optimized_xgboost"],
            "horizon": [5],
            "trading_date": pd.to_datetime(["2024-01-02"]),
        }
    )
    monkeypatch.setattr(pd, "read_parquet", lambda path: observations)
    assert store.explanation_origins("AAPL", "optimized_xgboost", 5)["origins"] == ["2024-01-02"]
    with pytest.raises(Unavailable):
        store.explanation_origins("AAPL", "mean", 5)
    validation = observations.assign(model="mean")
    monkeypatch.setattr(store, "validation", lambda spec: validation)
    result = store.forecast_origins("AAPL", "mean", 5)
    assert result["origins"] == [{"origin": "2024-01-02", "kind": "historical_validation"}]
