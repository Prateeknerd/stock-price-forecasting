# Time Series Analysis and Stock Price Forecasting

Can forecasting models beat a zero-return prediction on unseen daily stock returns? This project studies AAPL and MSFT over 1, 5 and 20 trading sessions, using SPY as a benchmark. It combines private Alpaca SIP data, reproducible research artifacts, a read-only FastAPI backend and a local Streamlit dashboard. The results describe a limited historical sample; they do not establish reliable future stock-price prediction.

The frozen 2025 test equal-weights the six stock–horizon comparisons. Historical Mean achieved **+1.28%** relative MAE improvement over zero return and optimized LightGBM achieved **+0.18%**. These small observed improvements were not statistically established. Nominal 90% optimized LightGBM intervals covered approximately **85%** of outcomes in a supplementary 2025 analysis. Prices are retrospectively adjusted, and their historical point-in-time availability is not fully verified.

## Research design

| Decision | Research protocol |
| --- | --- |
| Market | AAPL and MSFT in USD. SPY supplies a market reference. |
| History | Daily US exchange sessions in 2016–2025. Verified 2,514 records per symbol. |
| Forecast | Direct cumulative adjusted log return over 1, 5, or 20 sessions, issued after the origin session's bars are available. |
| Models | Zero return, historical mean, Ridge, XGBoost, LightGBM, optimized XGBoost and LightGBM, and LSTM. |
| Main comparison | Absolute error in return units. Expanding annual validation folds in 2022–2024 and a frozen 2025 test. |
| Provider | Alpaca historical SIP bars. Local private storage with versioned snapshot manifests. |

The two stocks share sector exposure and were selected retrospectively. SPY tracks the S&P 500 and has its own fees and distributions. Evidence from these assets will support conclusions about this sample.

## Historical data and audit

The first Phase 2 command checks four short Alpaca SIP windows, including a split, an ex-dividend date and Thanksgiving week. Its private output is a validated Parquet sample and a manifest. See the [sample audit guide](docs/sample-audit.md) for authentication, reproduction commands, schema and DuckDB queries.

```sh
uv run --locked --env-file .env.local python -m marketdata.sample
uv run --locked --env-file .env.local python -m marketdata.ingest
```

The full snapshot contains 7,542 paired raw and adjusted daily bars with complete calendar coverage. Provider rights restrict redistribution; the data is not included in Git. The audit flags two SPY dividend discrepancies that affect benchmark-return interpretation. Read the [dataset audit and reproduction guide](docs/ingestion.md) before using SPY adjusted returns.

## Training features

The pipeline generates 39 features, including historical returns, moving averages, RSI, MACD, volatility, volume, SPY-relative and calendar features; the fitted tabular models use 34. Features use observations through the forecast origin and targets are stored separately. Run `uv run --locked python -m src.features.pipeline` to generate private training-only datasets. The [feature dictionary and protocol](docs/features.md) explains indicators, correction policy, warm-up, validation boundaries and DuckDB inspection.

## Baseline validation

The [baseline methodology](docs/baselines.md) documents reproducible annual 2022–2024 validation of zero-return, historical-mean and Ridge forecasts, including local MLflow tracking. The resulting forecasts and findings report remain private.

## Gradient boosting

The [boosting methodology](docs/boosting.md) describes XGBoost and LightGBM configurations, purged inner selection, persistence, and comparison against the baseline folds. Validation forecasts and the detailed report remain private.

## Sequential forecasting

The [LSTM methodology](docs/lstm.md) describes 30-session sequences, training-only scaling, chronological early stopping, CPU and GPU execution, and model persistence.

## Controlled optimization

The [optimization methodology](docs/optimization.md) documents bounded Optuna studies, purged inner folds, selected boosting configurations, and validation comparisons. Detailed forecasts and experiment artifacts remain private.

## Frozen final evaluation

The [final evaluation guide](docs/final-evaluation.md) explains the one-fit 2025 holdout, frozen model manifest, historical forecast backtest, paired block bootstrap, and private results.

## Architecture

```mermaid
flowchart LR
    A[Historical bars and corporate actions] --> B[Validate against exchange sessions]
    B --> C[Private Parquet snapshot and manifest]
    C --> D[DuckDB audit and exploratory analysis]
    C --> E[Features and forward labels by ticker]
    E --> F[Purged walk-forward evaluation]
    F --> G[Frozen models and calibration]
    G --> H[Read-only FastAPI]
    C --> H
    H --> I[Streamlit dashboard]
    J[Incremental pipeline] --> C
```

Pandas and NumPy handle time-indexed transforms; Parquet and DuckDB provide local analytical storage. The [research protocol](docs/research-protocol.md) defines timing, targets and the holdout. The historical backtest contains stored validation and test forecasts, not trading returns. The [uncertainty and explainability guide](docs/uncertainty-explainability.md) describes maturity-aware intervals and retrospective SHAP explanations.

## Local and container use

The [dashboard guide](docs/dashboard.md) explains local API and Streamlit startup. The [container guide](docs/container-deployment.md) describes the two-service Compose setup and its read-only private artifact mounts. Docker and Compose are needed for that route. Private provider data, model weights, calibration outputs and reports are not distributed in Git; without them the API starts but reports that models are not ready. The container images and runtime require verification on a working Docker engine.

The workflow in `.github/workflows/checks.yml` defines lint, formatting, both lockfiles, dependency checks, offline synthetic tests, Compose validation, image builds and artifact-independent container smoke checks. It does not publish images or deploy the application. The revised workflow's hosted result is only known after it runs on GitHub.

## Local checks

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

The dashboard uses a separate `dashboard/uv.lock` to preserve the frozen research environment. Tests use synthetic fixtures and require no credentials. Private artifacts and provider rights are needed for real-data integration; see the [reproduction guide](docs/container-deployment.md#reproducing-private-artifacts).

## Repository guide

Phase 13 adds a local Streamlit dashboard for market history, forecasts,
model comparisons, backtests, SHAP explanations and data status. Setup and
interpretation are in the [dashboard guide](docs/dashboard.md).

Phase 12 adds a read-only local FastAPI backend. See the
[API backend guide](docs/api-backend.md) for startup, endpoints, validation,
forecast provenance and security limitations.

Phase 11 provides a local incremental data and frozen-model forecasting
pipeline with immutable snapshots and repeatable runs. Commands, scheduling,
corporate-action safeguards and limitations are in the
[pipeline operations guide](docs/pipeline-operations.md).

Phase 10 adds maturity-aware empirical forecast intervals and SHAP explanations
for the frozen optimized tree models. The supplementary 2025 interval results
are post-evaluation and do not provide guaranteed coverage. Methodology,
limitations, verification and reproduction are documented in
[forecast uncertainty and explanations](docs/uncertainty-explainability.md).
Detailed results and figures are generated locally in the ignored
`reports/generated/phase-10-findings.md`.

| Path | Contents |
| --- | --- |
| `configs/research.toml` | Stock universe, scope, session conventions, dates and model evaluation settings |
| `docs/data-sources.md` | Access requirements, rights and Phase 2 audit plan |
| `docs/research-protocol.md` | Mathematical targets, leakage controls, scoring and freeze policy |
| `docs/roadmap.md` | Phase status, verified environment and next milestones |
| `marketdata/` | Read-only provider client, sample checks, historical ingestion, private snapshots and SQL queries |
| `tests/` | Offline configuration, calendar, provider, validation, storage and replay tests |
| `pyproject.toml`, `uv.lock`, `.python-version` | Dependency declaration, resolved versions and interpreter pin |
| `.github/workflows/checks.yml` | Offline checks on pushes and pull requests |

Local checks are recorded in the [roadmap](docs/roadmap.md). The first hosted CI run stopped during interpreter setup on Ubuntu 26.04. The updated workflow uses Ubuntu 24.04, which provides the pinned interpreter. Hosted verification of this change awaits publication. Training, API, Docker and dashboard usage will be documented when those components run. Project results, charts, screenshots and artifacts require a review of applicable data rights before external publication.
