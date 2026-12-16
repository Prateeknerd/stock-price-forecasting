# Local forecasting API

The backend is a read-only FastAPI application over the verified frozen research artifacts and completed Phase 11 pipeline runs. It has no endpoint that updates data, trains a model or recalibrates intervals. Routing and Pydantic request/forecast response schemas are in `src/api/app.py` and `src/api/schemas.py`; `src/api/service.py` provides read-only DuckDB and Parquet access, model caching and CPU inference. No PostgreSQL or external service is required.

FastAPI, Pydantic and Uvicorn are already installed as locked MLflow dependencies in this project. The existing dependency declarations and lockfile remain unchanged because the Phase 10 calibration freeze hashes them. Install the existing locked environment with `uv sync --locked`.

```powershell
uv run --locked uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for Swagger UI and `http://127.0.0.1:8000/openapi.json` for the generated OpenAPI schema. The Swagger UI JavaScript and CSS use FastAPI's default CDN and need network access to load; the OpenAPI JSON remains local. See [FastAPI's testing documentation](https://fastapi.tiangolo.com/tutorial/testing/) and [Uvicorn's settings](https://uvicorn.dev/settings/).

## Endpoints

| Method and path | Inputs and output |
| --- | --- |
| `GET /health` | Server status and separate verified-model readiness. |
| `GET /stocks` | Supported AAPL and MSFT stocks and SPY benchmark. |
| `GET /market/history` | `ticker` (AAPL, MSFT or SPY), `start`, `end`, `limit`, `offset`; raw and all-adjusted OHLCV from the frozen snapshot with source and freshness metadata. |
| `GET /market/indicators` | Same range and pagination; frozen feature definitions for relative SMA and EMA, RSI, relative MACD, volatility and Bollinger width. Warm-up values may be null. |
| `GET /models` | Eight model identifiers, supported cells, frozen artifact hashes and historical-mean default. |
| `GET /models/compare` | Per-stock and horizon validation and frozen 2025 test return and price MAE/RMSE, directional accuracy and relative MAE improvement against zero return. |
| `GET /metadata/status` | Verified snapshot coverage, model count and latest verified pipeline run, when present. |
| `GET /forecast/origins` | Available origins and provenance for a supported ticker, model and horizon. |
| `GET /explainability/origins` | Available precomputed SHAP origins for a supported ticker, optimized tree and horizon. |
| `POST /forecast` | JSON body with `ticker`, `horizon`, optional `model` and optional `origin`; point forecast and three frozen calibrated intervals. |
| `GET /backtest/results` | `ticker`, `model`, `horizon`, `start`, `end`, `limit`, `offset`; stored validation and frozen test actual/predicted values and errors. |
| `GET /explainability` | `ticker`, optimized tree `model`, `horizon`, `origin`; available precomputed SHAP base output and contributions. |

Dates use `YYYY-MM-DD`; ranges must be ordered and no longer than ten years. Pagination defaults to 100 and caps at 500. Forecast horizons are 1, 5 or 20 trading sessions. Model IDs are `zero`, `mean`, `ridge`, `xgboost`, `lightgbm`, `lstm`, `optimized_xgboost`, and `optimized_lightgbm`. The mean model is the default because its observed 2025 aggregate was best, but its small advantage was not statistically established.

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/market/history?ticker=AAPL&start=2024-01-02&end=2024-01-31&limit=5'
Invoke-RestMethod -Method Post 'http://127.0.0.1:8000/forecast' -ContentType 'application/json' -Body '{"ticker":"AAPL","horizon":5,"origin":"2025-01-02"}'
Invoke-RestMethod 'http://127.0.0.1:8000/explainability?ticker=AAPL&model=optimized_xgboost&horizon=5&origin=2024-01-02'
```

A forecast response contains `forecast_kind`, `origin`, `snapshot`, `model_version`, `predicted_return`, `origin_price`, `predicted_price`, `intervals`, `calibration_sha256`, freshness information and generation-time metadata. Each interval provides nominal coverage and lower and upper cumulative-log-return and adjusted-price bounds. Nominal coverage is not a guarantee; 90% optimized LightGBM intervals achieved approximately 85% coverage in the supplementary 2025 evaluation. No 2025 residual is used to recalibrate.

An explicit origin with an available Phase 9 2025 test prediction returns the stored `frozen_2025_historical` forecast without re-evaluating it; its original generation timestamp was not recorded and is reported as unknown. Available 2022–2024 walk-forward predictions are labeled `historical_validation`; their version identifies the verified forecast file rather than final-model weights, and no interval is supplied for these origins. For a completed, verified pipeline origin, or the latest available pipeline run when origin is omitted, the API loads the requested frozen model, reconstructs features from the run's verified snapshot, performs CPU inference and checks the result against the saved point forecast. `pipeline_offline_replay` is labeled separately from `pipeline_incremental_snapshot`; neither claims real-time availability. The first model load and inference have separate timing fields. Subsequent requests reuse the cached model after rechecking its artifact hash. Unsupported dates, stocks and horizons are rejected or return 404 when no artifact exists.

The 2022–2024 validation metrics are aggregated from hash-verified saved validation forecasts; the 2025 test metrics are read from the frozen verified metrics file. Backtest observations are read from those same frozen sources. The SHAP data and settings are hash-verified Phase 10 artifacts and explanations exist only for sampled origins and optimized trees. They are retrospective in-sample explanations of final models, not causal explanations or evidence of future accuracy.

## Security and operations

Bind only to loopback during this phase. There is no authentication or rate limiter; this application is not configured for public exposure. Requests are capped at 16 KiB, including streamed bodies. There are no user-supplied filesystem paths. CORS is disabled by default; set the comma-separated `FORECAST_API_CORS_ORIGINS` environment variable to explicit trusted origins if needed. Wildcard CORS is rejected. The API never returns credentials or internal error traces. Treat model files and private data as trusted local artifacts and protect their filesystem permissions; model hashes are checked before deserialization.

The original snapshot, model files, evaluation manifest, Phase 10 frozen calibration and explanation artifacts, Phase 11 snapshots/runs, Git history containing the Phase 9 freeze, and the reconciled training artifact must be available. A missing or altered artifact produces unavailable readiness or a sanitized 503. The model cache does not bypass the hash check. A 404 means the selected historical explanation or forecast was not generated; it should not be interpreted as a zero forecast. The historical data endpoint exposes only the frozen snapshot, while prediction from new data requires a successful separately executed Phase 11 run. Corporate-action completeness and historical publication timestamps cannot be independently established; see [pipeline operations](pipeline-operations.md).

Run `uv run --locked pytest -q -W error`, `uv run --locked ruff check .`, `uv run --locked ruff format --check .`, and `uv pip check --python .venv/Scripts/python.exe` in the configured environment. Offline tests use synthetic data and do not require private market files or credentials.
