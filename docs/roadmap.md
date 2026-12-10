# Development roadmap

## Phase 1 verification

The local Windows machine exposes 64-bit CPython 3.13.2. An isolated project environment resolved from the lockfile with uv 0.13.13. Imports and an offline round trip verified Pandas 3.1.2, NumPy 2.5.5, PyArrow 26.0.1, DuckDB 2.0.1 and exchange-calendars 4.13.4. Calendar checks cover a US holiday and a shortened session. Ruff lint, formatting, Pytest and the installed dependency compatibility check form the initial quality checks.

Git 2.53.0.windows.1 and the Docker 29.10.1 CLI are available. The NVIDIA driver reports an RTX 4050 Laptop GPU with 6,141 MiB of memory and driver 621.47. PyTorch is deferred to Phase 7. That phase must test the chosen wheel with a CUDA tensor operation before GPU training. Container runtime and hosted CI verification belong to later milestones.

## Delivery sequence

| Phase | Deliverable | Evidence for completion |
| --- | --- | --- |
| 1 · Initialization | Research configuration, provider review, protocol, reproducible environment and Git | Initial commit verified on public GitHub main. |
| 2 · Ingestion | Audited daily bars, action metadata, private Parquet snapshots and DuckDB queries | Entitlement and symbol coverage verified on small slices first. Repeat ingestion preserves hashes for unchanged data. |
| 3 · Time series analysis | Returns, drawdowns, volatility, ACF/PACF, ADF/KPSS and benchmark relationships using SciPy and Statsmodels | Training-period findings and test assumptions documented. |
| 4 · Features | Trailing trend, momentum, volatility, volume and benchmark features | Future perturbations leave earlier features unchanged. Labels align across holidays. |
| 5 · Baselines | Zero return, historical mean, Ridge and then Random Forest with scikit-learn | Same-origin validation errors per stock and horizon. First MVP milestone is the baseline-versus-Ridge comparison. |
| 6 · Boosting | XGBoost and LightGBM | Compare accuracy, run time and complexity under the same folds. |
| 7 · Sequences | Small direct PyTorch LSTM with chronological inner validation | Verify CPU or CUDA execution, fold-local normalization and early stopping. |
| 8 · Selection | Budgeted Optuna trials and local MLflow tracking | Record seeds, snapshot, fold results, trial budgets and run times. |
| 9 · Backtest | Freeze the candidate configurations and scoring code, replay historical forecasts | Align origins, actuals and errors. Delay opening 2025 until interval calibration rules in Phase 10 are fixed. |
| 10 · Uncertainty and explanations | Residual intervals, SHAP on sampled tree forecasts, final holdout report | Freeze once, run final evaluation once, then report paired errors, interval coverage/width and attribution limitations. |
| 11 · Automation | Repeatable local pipeline | Demonstrate retries, idempotency and artifact lineage. Add Prefect only if scheduling or recovery benefits justify it. |
| 12 · Inference | FastAPI loads versioned artifacts | Validate requests, freshness, historical versus new forecasts and missing inputs. |
| 13 · Dashboard | Six Streamlit and Plotly research views | Validate data transformations, units, intervals and actual chart rendering. |
| 14 · Delivery | Docker Compose, CI verification and reproducibility guide | Clean environment replay, local deployment checks and reviewed portfolio outputs. |

Use a single-market batch pipeline first. Daily observations across two stocks provide little justification for distributed compute, a second dataframe engine or a Temporal Fusion Transformer. Add a second market only after resolving cross-exchange data availability, closing times, calendars, currencies and sample selection. ARIMA and ETS belong to a separate project.

Phase 1 was published to public GitHub main at `c8764a0f9a649cefc8ef66e7823efd072a4ceac1`. Local and remote hashes matched and the working tree was clean immediately after publication. The first hosted run failed at Python setup on Ubuntu 26.04. The local workflow fix selects Ubuntu 24.04 from the upstream Python build manifest.

Phase 2 completed locally. Authenticated samples passed for all three tickers. The audited snapshot contains 2,514 aligned sessions per ticker, and offline replay reproduced its hash. All 25 offline tests, Ruff checks and dependency checks passed. Two benchmark distributions need reconciliation before affected SPY returns can be interpreted. Phase 3 awaits approval. [Dataset audit](ingestion.md)

After each phase, inspect tests, lint, dependencies, staged changes and potential secrets or market data. Commit the reviewed phase, request approval before pushing and verify the remote hash after an approved push.
