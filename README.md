# Time Series Analysis and Stock Price Forecasting

Can forecasting models beat a zero-return prediction on unseen daily stock returns? This project will measure the answer separately for two US stocks and three horizons. The initial repository contains the research design, reproducible environment, and offline checks. Forecasts and performance estimates start in later phases.

## Research design

| Decision | Initial choice |
| --- | --- |
| Market | AAPL and MSFT in USD. SPY supplies a market reference. |
| History | Daily US exchange sessions in calendar years 2016–2025, subject to data audit. |
| Forecast | Direct cumulative adjusted log return over 1, 5, or 20 sessions, issued after the origin session's bars are available. |
| First research milestone | Compare zero return, historical mean return and Ridge on identical origins, per stock and horizon. |
| Main comparison | Absolute error in return units. Expanding annual validation folds in 2022–2024 and a sealed 2025 test. |
| Provider | Proposed Alpaca historical SIP bars. Local private storage with versioned snapshot manifests. |

The two stocks share sector exposure and were selected retrospectively. SPY tracks the S&P 500 and has its own fees and distributions. Evidence from these assets will support conclusions about this sample.

## Planned architecture

```mermaid
flowchart LR
    A[Historical bars and corporate actions] --> B[Validate against exchange sessions]
    B --> C[Private Parquet snapshot and manifest]
    C --> D[DuckDB audit and exploratory analysis]
    C --> E[Features and forward labels by ticker]
    E --> F[Purged walk-forward evaluation]
    F --> G[Versioned models and forecast records]
    G --> H[FastAPI inference]
    H --> I[Streamlit analytics]
```

One machine can hold this daily dataset in memory. Pandas and NumPy handle time-indexed transforms. PyArrow preserves types in Parquet and DuckDB can query the same files directly. Each training stage will consume an explicit snapshot. The API will load artifacts trained offline. The [research protocol](docs/research-protocol.md) defines forecast timing, target units, model comparisons and the holdout.

## Reproduce Phase 1

The tested Windows environment uses CPython 3.13.2 and uv 0.13.13. From the repository root, the following PowerShell commands install uv into an isolated tooling environment and use the committed lockfile for project dependencies.

```powershell
py -3.13 -m venv .venv-tools
.\.venv-tools\Scripts\python.exe -m pip install uv==0.13.13
$uv = (Resolve-Path .\.venv-tools\Scripts\uv.exe).Path
& $uv sync --locked
& $uv run --locked ruff check .
& $uv run --locked ruff format --check .
& $uv run --locked pytest -q
& $uv pip check --python .\.venv\Scripts\python.exe
```

If uv is already on PATH, use `uv` directly. Dependency changes belong in `pyproject.toml` and the corresponding `uv.lock` update in the same commit. The tests run offline after installation. The storage test writes two synthetic integer identifiers to a temporary Parquet file.

## Repository guide

| Path | Contents |
| --- | --- |
| `configs/research.toml` | Stock universe, scope, session conventions, dates and model evaluation settings |
| `docs/data-sources.md` | Access requirements, rights and Phase 2 audit plan |
| `docs/research-protocol.md` | Mathematical targets, leakage controls, scoring and freeze policy |
| `docs/roadmap.md` | Phase status, verified environment and next milestones |
| `tests/test_foundation.py` | Research configuration, exchange calendar and storage checks |
| `pyproject.toml`, `uv.lock`, `.python-version` | Dependency declaration, resolved versions and interpreter pin |
| `.github/workflows/checks.yml` | Offline checks on pushes and pull requests |

Local checks are recorded in the [roadmap](docs/roadmap.md). Hosted CI awaits the first approved push. Training, API, Docker and dashboard usage will be documented when those components run. Project results, charts, screenshots and artifacts require a review of applicable data rights before external publication.
