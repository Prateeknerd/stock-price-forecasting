# Baseline forecasting

Run from the repository root using the locked environment and the verified private Phase 2 snapshot.

```powershell
uv sync --locked
uv run --locked python -m src.baselines.run
uv run --locked python -m src.baselines.report
```

The result files and local MLflow SQLite database and model artifacts are under ignored `data/baselines/`. The report is `reports/generated/phase-5-findings.md`. MLflow logs each ticker, horizon, year and model as a separate run with configuration, feature order, data snapshot, training rows, metrics, duration and the fitted Ridge model. Each stored Ridge artifact is reloaded and its predictions compared before logging. Re-running creates additional experiment runs. It overwrites the latest local forecast and metric tables.

## Chronology

The validation panel queries the original snapshot only for 2016-01-01 through 2024-12-31. It retains all earlier sessions as indicator lookback and joins Phase 3's SPY correction to 2016–2021. The benchmark price after 2021 uses the original snapshot adjustment basis. The assembled training feature values have been compared against the Phase 4 training dataset.

Each annual fold refits once before its first session, then emits daily forecasts for the rest of the year. Only training labels with maturity strictly earlier than that first origin are eligible. Validation labels must mature before the following January. This excludes the final h origins of each year for horizon h. The same complete-feature and target-availability mask is used for all three models for a given stock, horizon and year. The first observed stock and SPY bars at the origin are assumed available by 08:00 New York time on the next session. Actual historical publication timestamps are unavailable.

The common-origin rule removes warm-up rows. Median imputation is included in the Ridge pipeline and fitted only on training rows, although current folds use complete predictors. StandardScaler and Ridge are also fitted independently inside each training window. Models are separate for each stock and horizon.

## Model choices

The zero-return prediction is 0. The historical mean prediction is h times the mean of origin-session daily log returns across eligible training rows. It is re-estimated per stock, horizon and annual fold. This uses only training sessions whose h-session target has matured before the fold.

Ridge candidates have alpha 0.1, 10 and 1000. A purged expanding annual search on 2019–2021 selects by equally weighted annual return MAE. The resulting stock–horizon choice is fixed across the three validation folds. Search folds are within the initial training period. This is a deliberately small search and the chosen alpha landed at the highest tested value in each case. No validation-period outcomes are used for this choice.

The 34 ordered Ridge predictors exclude four rolling means, each exactly the corresponding sum divided by its window, and relative_return_20, which is exactly the stock return_sum_20 minus spy_return_20. This removes documented identities by formula rather than selecting on validation outcomes.

For every model, return MAE and RMSE compare cumulative log returns. Price metrics compare implied adjusted levels, origin adjusted close times exp(predicted or realized cumulative log return). Directional accuracy uses equality of signs. A zero prediction is correct only if the realized return is exactly zero. Relative MAE improvement is 1 − model MAE / zero-model MAE for each ticker, horizon and year. An aggregate averages those 18 cell-level improvements equally. Price errors remain separated by stock. No significance claim is made for overlapping horizons.

## Limitations

The price histories are retrospectively adjusted and can be revised. SPY's 2016 and 2018 corrections use later retrieved data. Historical publication times are not verified. The validation data comprises two retrospectively selected technology stocks and a single market benchmark. The final held-out test has not been evaluated. Local serialized models and reports can contain provider-derived information and are excluded from Git.
