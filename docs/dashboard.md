# Local financial analytics dashboard

The Streamlit dashboard reads the local FastAPI service. It does not open private Parquet files, deserialize forecasting models, train models or update data. The API client, presentation transformations and page views are separated in `dashboard/`. The backend provides read-only metadata, available forecast and explanation origins, SPY history and price-error metrics for the dashboard.

## Start locally

Use two terminals from the repository root. Install each locked environment and leave both services running:

```powershell
uv sync --locked
uv run --locked uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

```powershell
uv sync --locked --project dashboard
uv run --locked --project dashboard streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true --browser.gatherUsageStats false
```

Open `http://127.0.0.1:8501` on the same machine. `FORECAST_API_URL` may point to another loopback HTTP port; the client rejects non-loopback addresses, credentials and redirects. The dashboard has its own lockfile and environment because the Phase 10 calibration freeze hashes the original project dependency files. Keep both services on localhost; they do not have public-access authentication.

## Views

- **Market overview:** adjusted close, raw OHLC candlesticks and volume, adjusted daily returns, and normalized AAPL/MSFT/SPY comparisons. Coverage and the latest shown session are labeled.
- **Technical analysis:** verified SMA/EMA ratios, RSI, relative MACD, volatility and Bollinger width from the API. Displayed moving-average levels and Bollinger bands are algebraic conversions of the API's ratios and width. Warm-up values may be missing.
- **Stock price forecasting:** choose a supported stock, model, session horizon and available origin, then load the forecast. The historical-mean model is the default. The page labels historical validation, frozen 2025 test and pipeline snapshots separately, shows provenance and displays verified 80%, 90% and 95% intervals when available.
- **Model comparison:** frozen validation or test MAE, RMSE, adjusted-price errors, directional accuracy and improvement versus zero. The aggregate weights the six stock–horizon cells equally when all are selected.
- **Historical backtesting:** paginated saved actual and predicted returns/prices, errors and 20-observation rolling MAE. The rolling calculation resets at each 200-row page. An optional horizon chart uses full-period comparison metrics.
- **SHAP explainability:** sampled optimized-tree explanations, local contributions, base and predicted output. Correlated indicators can share attribution; SHAP values are not causal effects.
- **Data quality and pipeline status:** verified snapshot coverage, model readiness and the latest verified run when present.

The data are historical rather than live. Retrospective adjustment and provider corporate-action completeness have limitations described in [pipeline operations](pipeline-operations.md). The 2025 test was already evaluated, and the small observed historical-mean advantage was not statistically established. The nominal 90% optimized LightGBM interval achieved roughly 85% supplementary 2025 coverage; intervals are not guaranteed price ranges. SHAP explanations are retrospective in-sample explanations of final models. Backtest accuracy is not realized investment return.

## Freshness, screenshots and troubleshooting

Read-only API responses are cached for up to 45 seconds; the sidebar discloses this. A loaded forecast stays in the current session when changing the interval selector and can be refreshed with **Load forecast**. Historical ranges are capped at 1,500 market rows; narrow long ranges to see later sessions. The backtest page requests only one page at a time.

The dashboard was visually inspected locally, including navigation, charts, forecast intervals and the API-unavailable message. Screenshots can contain provider-derived prices and forecasts: capture them locally for internal review only under the ignored `reports/generated/` directory, and do not commit or publish them without confirming redistribution rights. No restricted screenshot is included in this repository.

If the API is unavailable, start it first and confirm `http://127.0.0.1:8000/health`. A missing or altered private snapshot, model, calibration or Phase 9 Git object can make readiness unavailable. Forecast origins and explanations are shown only when verified artifacts exist; empty selections are not zero forecasts. The dashboard does not create a newer snapshot or infer new data availability. See the [API guide](api-backend.md) and [pipeline guide](pipeline-operations.md) for artifact prerequisites and recovery.

Run root tests with `uv run --locked pytest -q -W error`, and check formatting and lint with `uv run --locked ruff format --check .` and `uv run --locked ruff check .`. Verify both lockfiles with `uv lock --check` and `uv lock --check --project dashboard`, and check both environments with `uv pip check --python .venv/Scripts/python.exe` and `uv pip check --python dashboard/.venv/Scripts/python.exe` on Windows. Routine tests use synthetic fixtures and require no private market data or credentials.
