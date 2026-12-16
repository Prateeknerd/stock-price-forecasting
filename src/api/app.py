"""Local read-only FastAPI application over verified research artifacts."""

import logging
import os
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from marketdata.sample import ROOT
from src.api.schemas import ForecastRequest, ForecastResponse, MarketTicker, Model, Ticker
from src.api.service import Store, Unavailable

LOG = logging.getLogger(__name__)
MAX_BODY = 16 * 1024


class BodyTooLarge(Exception):
    pass


class BodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope["headers"])
        length = headers.get(b"content-length", b"0")
        try:
            if int(length) < 0 or int(length) > MAX_BODY:
                raise BodyTooLarge
        except (ValueError, BodyTooLarge):
            response = JSONResponse({"error": "request_too_large"}, status_code=413)
            await response(scope, receive, send)
            return
        chunks = []
        size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > MAX_BODY:
                response = JSONResponse({"error": "request_too_large"}, status_code=413)
                await response(scope, receive, send)
                return
            chunks.append(chunk)
            if not message.get("more_body", False):
                break
        delivered = False

        async def replay():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": b"".join(chunks), "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


def period(start, end):
    if end < start or (end - start).days > 3660:
        raise HTTPException(422, "Date range must be ordered and at most ten years")
    if end > date.today():
        raise HTTPException(422, "Future dates are unavailable")


def create_app(root: Path = ROOT, *, store=None, cors_origins=None):
    api = FastAPI(
        title="Local Financial Forecast API",
        version="0.1.0",
        description="Read-only research artifacts; intervals are not guaranteed or real time.",
    )
    api.state.store = store if store is not None else Store(root)
    origins = (
        cors_origins
        if cors_origins is not None
        else [
            x.strip()
            for x in os.environ.get("FORECAST_API_CORS_ORIGINS", "").split(",")
            if x.strip()
        ]
    )
    if "*" in origins:
        raise ValueError("Wildcard CORS is not supported")
    api.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        allow_credentials=False,
    )
    api.add_middleware(BodyLimit)

    @api.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return JSONResponse(
            {"error": "invalid_request", "detail": "Check request fields and constraints."},
            status_code=422,
        )

    @api.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        return JSONResponse(
            {"error": "invalid_request", "detail": exc.detail}, status_code=exc.status_code
        )

    @api.exception_handler(Unavailable)
    async def unavailable(request: Request, exc: Unavailable):
        return JSONResponse({"error": "not_found", "detail": str(exc)}, status_code=404)

    @api.exception_handler(Exception)
    async def error(request: Request, exc: Exception):
        LOG.error("Artifact access failed: %s", type(exc).__name__)
        return JSONResponse(
            {"error": "artifact_unavailable", "detail": "Verified data or models are unavailable."},
            status_code=503,
        )

    @api.get("/health")
    def health() -> dict[str, str]:
        try:
            ready = api.state.store.ready()
        except Exception:
            ready = False
        return {"status": "ok", "model_readiness": "ready" if ready else "unavailable"}

    @api.get("/stocks")
    def stocks() -> dict:
        return {
            "stocks": [
                {"ticker": "AAPL", "name": "Apple"},
                {"ticker": "MSFT", "name": "Microsoft"},
            ],
            "benchmark": "SPY",
        }

    @api.get("/market/history")
    def history(
        ticker: MarketTicker,
        start: date,
        end: date,
        limit: int = Query(100, ge=1, le=500),
        offset: int = Query(0, ge=0, le=100000),
    ) -> dict:
        period(start, end)
        return api.state.store.history(ticker, start, end, limit, offset)

    @api.get("/market/indicators")
    def indicators(
        ticker: Ticker,
        start: date,
        end: date,
        limit: int = Query(100, ge=1, le=500),
        offset: int = Query(0, ge=0, le=100000),
    ) -> dict:
        period(start, end)
        return api.state.store.indicators(ticker, start, end, limit, offset)

    @api.get("/models")
    def models() -> dict:
        return api.state.store.model_list()

    @api.get("/models/compare")
    def compare() -> dict:
        return api.state.store.compare()

    @api.get("/metadata/status")
    def status() -> dict:
        return api.state.store.status()

    @api.get("/forecast/origins")
    def forecast_origins(ticker: Ticker, model: Model, horizon: int) -> dict:
        if horizon not in (1, 5, 20):
            raise HTTPException(422, "Unsupported horizon")
        return api.state.store.forecast_origins(ticker, model, horizon)

    @api.get("/explainability/origins")
    def explanation_origins(ticker: Ticker, model: Model, horizon: int) -> dict:
        if horizon not in (1, 5, 20):
            raise HTTPException(422, "Unsupported horizon")
        return api.state.store.explanation_origins(ticker, model, horizon)

    @api.post("/forecast", response_model=ForecastResponse)
    def forecast(request: ForecastRequest) -> dict:
        if request.origin is not None and request.origin > date.today():
            raise HTTPException(422, "Future dates are unavailable")
        return api.state.store.forecast(
            request.ticker, request.horizon, request.model, request.origin
        )

    @api.get("/backtest/results")
    def backtest(
        ticker: Ticker,
        model: Model,
        horizon: int,
        start: date,
        end: date,
        limit: int = Query(100, ge=1, le=500),
        offset: int = Query(0, ge=0, le=100000),
    ) -> dict:
        period(start, end)
        if horizon not in (1, 5, 20):
            raise HTTPException(422, "Unsupported horizon")
        return api.state.store.backtest(ticker, model, horizon, start, end, limit, offset)

    @api.get("/explainability")
    def explainability(ticker: Ticker, model: Model, horizon: int, origin: date) -> dict:
        if horizon not in (1, 5, 20):
            raise HTTPException(422, "Unsupported horizon")
        if origin > date.today():
            raise HTTPException(422, "Future dates are unavailable")
        return api.state.store.explanation(ticker, model, horizon, origin)

    return api


app = create_app()
