# Gradient-boosted forecasting

The pipeline compares XGBoost and LightGBM with the saved Phase 5 forecasts. It uses the same corrected SPY series, 34 predictor names and order, complete-case origin mask, targets, maturity dates and annual folds. Separate models are fitted for each stock, horizon and validation year. Before fitting each outer fold, an alignment check compares the saved zero-return origins, maturity dates, outcomes and origin prices with the current dataset.

## Reproduction

With the private snapshot and Phase 5 output available, run from the repository root:

```powershell
uv sync --locked
uv run --locked python -m src.boosting.run
uv run --locked python -m src.boosting.report
```

The first command trains and evaluates 36 outer-fold models. The report combines those outcomes with the three baseline families and writes a private `reports/generated/phase-6-findings.md`. The final 2025 test remains outside the source query. Phase 5 forecasts are not overwritten.

Each successful execution writes to a new ignored `data/boosting/runs/<id>/` directory containing separate Parquet metrics and forecasts, selection details and 36 serialized models. The latest pointer changes only after a full run succeeds. The reusable `ForecastModel.predict` method checks predictor names, exact order, input infinities and output shape. The serialized wrapper contains the estimator, feature list and ticker, horizon, fold, source snapshot, candidate configuration and seed metadata. Each model is reloaded and checked against its recorded forecasts. Serialized model files must only be loaded from trusted local storage.

## Configurations and selection

Each family tests two fixed candidate configurations on purged 2019, 2020 and 2021 inner folds. The candidate with the lowest equally weighted mean fold MAE is selected separately per stock and horizon, with ties resolved in listed order. Selection is frozen before the 2022–2024 outer validation. No Optuna search, early stopping or validation-driven feature selection is performed.

| Family | Candidate 0 | Candidate 1 | Shared settings |
| --- | --- | --- | --- |
| XGBoost | depth 2, 100 trees, learning rate 0.03 | depth 3, 150 trees, learning rate 0.03 | squared-error objective, row and feature fractions 0.8, min child weight 10, L1 0, L2 10, histogram trees |
| LightGBM | depth 2, 4 leaves, 100 trees, learning rate 0.03 | depth 3, 8 leaves, 150 trees, learning rate 0.03 | regression objective, row and feature fractions 0.8, 40 minimum child samples, L1 0, L2 10 |

Both use CPU, one thread and seed 42. The same 34-feature subset and fixed ordering as Ridge are used to preserve comparable observations and reduce exactly dependent features. The estimators support missing inputs, while the shared Phase 5 fold builder requires complete predictor rows. No scaler is fitted for either tree family.

## Evaluation and tracking

The stored results contain training return MAE and validation return MAE, return RMSE, adjusted-price MAE and RMSE, directional accuracy, relative return-MAE improvement, training time and batch inference time. Training MAE is in-sample. Validation predictions mature within the corresponding year. The zero-direction convention and equal-weight aggregation follow the [baseline methodology](baselines.md).

MLflow uses the existing local SQLite store and artifact directory, with one run per model, ticker, horizon and validation year. Each records the snapshot, configuration, feature list, training count, metrics and serialized model. Repeated executions add separate runs. Reproduction tests compare saved artifacts against recorded forecasts and independently recompute the Phase 5 baseline predictions.

## Interpretation

In the current validation run, both boosted models have lower in-sample MAE than validation MAE across the three horizons. The equal-cell aggregate relative improvement versus zero is negative for both. Some cells show improvement, while others show degradation. Detailed yearly comparisons and the descriptive high-volatility subset appear in the private report.

Differences are descriptive. Overlapping targets and common market conditions make forecast errors dependent. The selected companies are a small retrospective sample. The snapshot has retrospective corporate-action adjustments, and historical bar-availability timestamps are not established. Validation inspection has occurred, so the 2025 held-out period remains important for a frozen final comparison.
