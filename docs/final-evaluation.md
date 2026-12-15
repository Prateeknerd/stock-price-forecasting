# Frozen final evaluation and forecast backtest

The private machine-readable manifest at `data/final/manifest.json` was written after the pre-2025 models were fitted and before the test data was accessed. It records the source snapshot hash, feature ordering and configuration hashes, targets, model settings and artifact hashes, software versions and lockfile hash, code hashes, seeds, chronological boundaries, statistical comparison rules and selection policy.

The validation aggregate identified historical mean as the leading validation candidate. Zero return is the computationally simplest benchmark. Both designations were recorded before the test. The test-period ranking is descriptive and does not change either designation.

## Fitting and forecast schedule

Each model was fitted once using observations and labels available before the first 2025 forecast origin, January 2. Any training label with maturity at or after that origin was purged. The model set comprises zero return, historical mean, Ridge, original and optimized XGBoost, original and optimized LightGBM, and LSTM. Ridge and tree settings reproduce the selections from Phases 5–8. The LSTM uses its frozen architecture and the pre-specified 2024 inner stopping period, followed by a reinitialized fit on eligible pre-2025 sequences. No model is refitted during 2025.

Predictions use information through the origin session after its completed stock and SPY bars are available. The next-session 08:00 New York cutoff remains an assumption because historical publication timestamps are unavailable. All models use the same origins within each stock and horizon. Only labels maturing within the 2025 snapshot are scored. The final 1, 5 and 20 origins respectively are censored at year-end.

## Existing output and reproduction

The one-time evaluation is protected by a `test_started` marker. Final model artifacts, forecasts, metrics and the manifest are under ignored `data/final/`. Each final MLflow run contains the frozen manifest, model artifact, forecasts, configuration, timings and metrics. If tracking is interrupted after `forecast_ready` is written, `uv run --locked python -m src.final.tracking` resumes logging from the hash-verified saved forecasts. It does not retrain or re-evaluate. An already completed evaluation refuses another tracking run.

The following commands regenerate the report and charts from saved forecasts without retraining or re-evaluating the holdout:

```powershell
uv sync --locked
uv run --locked python -m src.final.report
uv run --locked python scripts/format_final_figures.py
```

The second command only adjusts axis-label layout on two figures. The frozen evaluator and its outputs remain unchanged. The report is at `reports/generated/phase-9-findings.md`. For an independent full reproduction, use a fresh isolated copy containing the same private source snapshot and prior-phase artifacts. In that copy, run `python -m src.final.training`, then `python -m src.final.freeze`, then `python -m src.final.evaluate`. Those commands do not overwrite an existing final run.

## Results and interpretation

The private report contains the full per-stock, per-horizon return and adjusted-price metrics, descriptive validation/test ranks, forecast and error plots, fixed-threshold volatility regimes and paired block-bootstrap intervals. Its aggregate averages six relative-MAE improvements equally, one for each stock–horizon pair. Historical validation averages 18 cells, one for each stock–horizon–year combination. These are different time spans with the same per-cell weighting rule. Price errors are never averaged across assets.

The preselected historical-mean model had the highest descriptive aggregate in both periods. It was not best in every test cell. Optimized boosting retained a smaller aggregate advantage over its original counterparts, while its advantage over zero return was close to zero. The individual test-year ranking is descriptive and did not alter the frozen model choices.

Paired absolute-error differences against zero return use 2,000 seeded circular moving-block bootstrap resamples at block lengths 20 and 60. Intervals are exploratory and unadjusted for multiple comparisons. Forecast horizons overlap, and a single year may not represent future regimes. High-volatility thresholds are each stock's 80th percentile of scored 2022–2024 one-session-origin trailing volatility, fixed in the manifest.

The historical backtest combines prior validation forecast files and final test forecasts. For earlier forecasts, `model_version` identifies the SHA-256 of the source forecast artifact, since the old forecast rows did not record individual model hashes. Final forecasts contain their actual frozen model-artifact hashes. All forecasts are historical research records.

The source contains retrospectively adjusted prices and the separately documented SPY correction. Historical data revisions and original arrival times remain unknown, so this does not establish a fully point-in-time trading simulation. No trading strategy is evaluated.

MLflow's installed SQLAlchemy 2.1 combination emitted a deprecation warning during pre-freeze testing. SQLAlchemy was constrained to the compatible 2.0 series before the environment was frozen.
