"""Offline dashboard client and presentation transformations."""

import json
import urllib.error

import numpy as np
import pytest

from dashboard.api_client import APIClient, APIError
from dashboard.transforms import (
    backtest,
    comparison,
    frame,
    indicator_levels,
    interval_rows,
    normalized,
    shap_rows,
)


class Response:
    def __init__(self, value):
        self.data = json.dumps(value).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, limit):
        return self.data[:limit]


def test_client_validation_and_local_only(monkeypatch):
    for url in (
        "https://example.com",
        "http://example.com",
        "http://localhost:8000/path",
        "http://user:pass@localhost",
    ):
        with pytest.raises(ValueError):
            APIClient(url)
    client = APIClient("http://127.0.0.1:8000", timeout=1)
    monkeypatch.setattr(client, "_open", lambda request: Response({"rows": [{"ticker": "AAPL"}]}))
    assert client.rows("/market/history", {"ticker": "AAPL"})["rows"][0]["ticker"] == "AAPL"
    with pytest.raises(ValueError):
        client.request("/../../secret")
    monkeypatch.setattr(client, "_open", lambda request: Response({"rows": "bad"}))
    with pytest.raises(APIError, match="invalid table"):
        client.rows("/market/history", {})

    def fail(*args, **kwargs):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(client, "_open", fail)
    with pytest.raises(APIError, match="unavailable"):
        client.request("/health")


def test_pagination_is_bounded(monkeypatch):
    client = APIClient()
    offsets = []

    def rows(path, params):
        offsets.append(params["offset"])
        return {"rows": [{"id": i} for i in range(params["limit"])]}

    monkeypatch.setattr(client, "rows", rows)
    result = client.pages("/market/history", {}, max_rows=1200)
    assert len(result["rows"]) == 1200 and offsets == [0, 500, 1000]


def test_prices_and_indicator_levels():
    prices = frame(
        [
            {"ticker": "AAPL", "trading_date": "2024-01-03", "adj_close": 110.0},
            {"ticker": "AAPL", "trading_date": "2024-01-02", "adj_close": 100.0},
        ]
    )
    performance = normalized(prices)
    np.testing.assert_allclose(performance.normalized, [100, 110])
    assert performance.daily_return.iloc[1] == pytest.approx(10.0)
    indicators = frame(
        [
            {
                "ticker": "AAPL",
                "trading_date": "2024-01-03",
                "price_sma_20": 0.1,
                "bollinger_width_20": 0.4,
            }
        ]
    )
    merged = indicator_levels(prices, indicators)
    assert merged.price_sma_20_level.iloc[0] == pytest.approx(100)
    assert merged.bollinger_lower.iloc[0] == pytest.approx(80)
    assert merged.bollinger_upper.iloc[0] == pytest.approx(120)
    assert frame([]).empty


def test_comparison_equal_cell_weight_and_filter():
    rows = []
    for ticker in ("AAPL", "MSFT"):
        for horizon in (1, 5, 20):
            rows.append(
                {
                    "ticker": ticker,
                    "horizon": horizon,
                    "model": "mean",
                    "period": "test",
                    "return_mae": 0.1,
                    "return_rmse": 0.2,
                    "price_mae": 1,
                    "price_rmse": 2,
                    "directional_accuracy": 0.5,
                    "relative_mae_improvement": 0.02 if ticker == "AAPL" else 0.0,
                }
            )
    assert comparison(rows, "test").relative_mae_improvement.iloc[0] == pytest.approx(0.01)
    assert comparison(rows, "test", "AAPL", "5").relative_mae_improvement.iloc[0] == pytest.approx(
        0.02
    )
    assert comparison([], "test").empty


def test_backtest_interval_and_shap_empty_states():
    data = backtest(
        [
            {"trading_date": f"2024-01-{i:02}", "actual_return": 0.1, "predicted_return": 0.0}
            for i in range(1, 6)
        ],
        rolling=3,
    )
    assert data.rolling_mae.iloc[-1] == pytest.approx(0.1)
    assert backtest([]).empty and interval_rows({"intervals": []}).empty
    with pytest.raises(ValueError, match="bounds"):
        interval_rows(
            {"intervals": [{"nominal_coverage": 0.9, "lower_price": 5, "upper_price": 4}]}
        )
    assert (
        len(
            shap_rows(
                {"contributions": [{"feature": "rsi", "feature_value": 50, "shap_value": 0.1}]}
            )
        )
        == 1
    )
    with pytest.raises(ValueError):
        shap_rows({"contributions": "bad"})
