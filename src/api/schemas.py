"""Validated inputs and public constants for the local API."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Ticker = Literal["AAPL", "MSFT"]
MarketTicker = Literal["AAPL", "MSFT", "SPY"]
Model = Literal[
    "zero",
    "mean",
    "ridge",
    "xgboost",
    "lightgbm",
    "lstm",
    "optimized_xgboost",
    "optimized_lightgbm",
]
Horizon = Literal[1, 5, 20]
MODELS = (
    "zero",
    "mean",
    "ridge",
    "xgboost",
    "lightgbm",
    "lstm",
    "optimized_xgboost",
    "optimized_lightgbm",
)


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticker: Ticker
    horizon: Horizon
    model: Model = "mean"
    origin: date | None = Field(default=None, description="Available historical or pipeline origin")


class Interval(BaseModel):
    nominal_coverage: float
    lower_return: float
    upper_return: float
    lower_price: float
    upper_price: float


class ForecastResponse(BaseModel):
    ticker: Ticker
    horizon: Horizon
    origin: date
    model: Model
    model_version: str
    predicted_return: float
    origin_price: float
    predicted_price: float
    intervals: list[Interval]
    calibration_sha256: str | None
    interval_note: str
    forecast_kind: str
    snapshot: str
    data_through: date
    freshness: str
    generated_utc: str | None
    historical_generation_time: str | None
    model_load_ms: float | None
    timing: dict | None
