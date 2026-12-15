# Local financial pipeline operations

The Phase 11 pipeline runs locally in one Python process. Its stages verify the frozen artifacts, read the immutable parent snapshot through DuckDB, retrieve and validate an incremental Alpaca update, check corporate actions, write a separate content-addressed Parquet snapshot, rebuild the reconciled feature panel, load the frozen models, apply the frozen calibration, and write a private forecast artifact and execution manifest. No models are trained and no calibration is updated. The offline replay mode skips the network.

## Orchestration choice

Lightweight Python is sufficient for this single-machine daily workflow. The existing Alpaca client already bounds retries and handles rate limits; immutable snapshots, structured JSON events, run manifests and the local scheduler provide the needed dependencies, monitoring and restart behavior. Prefect would add a service and dependency without a demonstrated operational need at this scale. Independent functions in `src/pipeline/automation.py` can be tested without credentials. Existing provider requests use the configured SIP feed, which may require an entitlement; the fact that a session has closed does not establish provider availability.

## Preparation and execution

Use the locked project environment and retain the original private snapshot, Phase 9 model artifacts, historical validation sources, Phase 10 calibration and explanation artifacts. Integrity verification also requires the original Phase 9 Git commit locally. The script reads `APCA_API_KEY_ID` and `APCA_API_SECRET_KEY` from the process environment. Set these securely for the scheduled account; `.env.local` is ignored but is not automatically loaded. Do not put keys on command lines, in logs or in Git.

```powershell
# Read-only replay of the existing snapshot; no Alpaca call.
uv run --locked python -m src.pipeline.automation --origin 2025-12-31

# New sessions since the most recent successful incremental snapshot.
uv run --locked python -m src.pipeline.automation --live --origin YYYY-MM-DD

# Optional first new session and a supported forecast subset.
uv run --locked python -m src.pipeline.automation --live --start YYYY-MM-DD --origin YYYY-MM-DD --tickers AAPL

# Re-fetch a failed or stale request instead of using its archived response.
uv run --locked python -m src.pipeline.automation --live --refresh --origin YYYY-MM-DD
```

The start, when supplied, must be the first XNYS session after the selected snapshot. The pipeline fetches an additional overlap session to check historical revisions. It retrieves AAPL, MSFT and SPY together even if a forecast subset is requested, preserving a complete shared snapshot and benchmark alignment. Other forecast tickers and horizons are rejected. Cached requests are content-addressed and preserve provider request metadata and retrieval timestamps; `--refresh` re-fetches requests for a pending update. Once a snapshot has been accepted, later provider revisions are not automatically polled for the already accepted range.

For unattended operation, configure a local scheduler for the same user and project working directory to run `uv run --locked python -m src.pipeline.automation --live --today` hourly. `--today` uses US Eastern time, skips NYSE non-sessions and skips until 30 minutes after the actual exchange close, including early closes and daylight saving changes. Repeated successful calls reuse the existing run. Provider data may arrive later than this delay or the account may lack SIP access; inspect failures and retry after data is available. No scheduler is installed or enabled automatically, and the chosen delay is an operational threshold, not evidence of point-in-time data availability.

## Validation and failure handling

Raw and adjusted bars must match the exchange calendar and pass the existing OHLCV checks. A changed overlap, a reported corporate action, an unexplained adjustment-factor step above five basis points, or a raw close jump of at least 20% stops the update and leaves forecasts unavailable. This intentionally conservative rule flags both dividends and splits for manual review; it can block legitimate updates. Review the provider action archive and reconcile in a separately approved process before advancing the snapshot. The historical SPY dividend corrections remain exactly those in the frozen training construction; original prices are never changed. The provider is queried for complete action records, but independent completeness cannot be established; a missing action with no visible factor discrepancy can escape these checks. Run manifests carry this limitation.

The client retries transient network failures, HTTP 408/429 and selected server errors up to four attempts, honoring bounded provider delays. Authentication and validation errors fail without repeated retries. Failed CLI executions write a sanitized private JSON record under `data/pipeline/failures/`; a failure does not advance the latest-successful snapshot pointer. After correcting the cause, rerun the same command. The original immutable snapshot and previously completed forecast artifacts remain intact.

Features use only bars through the selected origin, preserve the 39 generated feature definitions and verify the frozen 34-model-predictor order. The 30-session LSTM input must be complete. Retrospectively adjusted bars and provider action revisions do not provide historical publication timestamps. A replay or a backdated live request therefore does **not** prove the input data were available at that historical time.

## Outputs and monitoring

Successful snapshots are stored under `data/pipeline/snapshots/<id>/`; the private run directory `data/pipeline/runs/<id>/` holds `forecasts.parquet` and a JSON manifest. Run identity includes the snapshot, origin, selected tickers, feature configuration, pipeline code, frozen model hashes and calibration hash. A repeat verifies and reuses the existing forecast file, while a hash mismatch fails rather than overwriting it. The manifest includes execution times, source, retrieved and new-record counts, stage status, forecast count, and artifact hashes. All output directories are ignored by Git.

Each point forecast represents cumulative log return for 1, 5 or 20 trading sessions; its implied adjusted price and 80%, 90% and 95% interval bounds are also saved. The fixed calibration was derived from pre-2025 residuals and may become stale. Supplementary 2025 coverage was below nominal levels, and intervals are not guaranteed future price ranges. See [uncertainty methodology and results](uncertainty-explainability.md).

Run the offline test suite with `uv run --locked pytest -q -W error`, and check `uv run --locked ruff check .`, `uv run --locked ruff format --check .` and `uv pip check --python .venv/Scripts/python.exe`. Synthetic tests do not need market data or credentials. Verify frozen inputs with `uv run --locked python -c "from src.uncertainty.calibration import verify_calibration; verify_calibration()"`.
