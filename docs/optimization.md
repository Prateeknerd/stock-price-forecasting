# Controlled hyperparameter optimization

Optuna selects one shared configuration per boosting family across AAPL and MSFT and the three horizons. This limits the budget to 20 sequential trials per family. Each trial fits separately for each of 18 stock–horizon–year cells in 2019–2021, using the existing purged expanding-window split. Its objective is the arithmetic mean of the 18 return-MAE values. Each cell has equal weight, but longer horizons tend to dominate the numerical objective because their errors are larger.

The study receives rows before 2022 only, with any targets maturing in 2022 or later masked. Its selections are fixed before the 2022–2024 outer folds. The same inner study is a subset of each outer training window. This design uses the full initial training period for a single bounded study rather than searching separately for every stock, horizon and outer year. It does not measure how selections would change if studies were re-run with later training windows.

## Search space

| Parameter | Search |
| --- | --- |
| Trees | 60 to 180 in increments of 20 |
| Learning rate | 0.01 to 0.08, log scale |
| Row and column sampling | Each 0.7 to 1.0 |
| L1 | 0 to 1 |
| L2 | 0.1 to 20, log scale |
| XGBoost depth and minimum child weight | Depth 2 or 3. Child weight 5, 10, 15 or 20. |
| LightGBM depth and leaves | Either depth 2 with 4 leaves or depth 3 with 8 leaves. |
| LightGBM minimum child samples | 20 to 80 in increments of 10 |

Squared-error XGBoost uses histogram trees. LightGBM uses regression and row subsampling on every iteration. Both run on one CPU thread with seed 42. Optuna's sequential TPE sampler uses seed 42 and eight startup trials. The first enqueued trial is the shared conservative Phase 6 configuration. No pruning or early stopping is used.

## Selected configurations and results

The selected XGBoost configuration used depth 2, 60 trees, learning rate 0.01080, child weight 20, row sampling 0.77275, column sampling 0.93227, L1 0.46565 and L2 8.29963. Its selected inner MAE was 0.03431 against 0.03610 for the reference candidate.

The selected LightGBM configuration used depth 3, 8 leaves, 60 trees, learning rate 0.01025, minimum child samples 70, row sampling 0.84085, column sampling 0.75165, L1 0.36386 and L2 1.26117. Its selected inner MAE was 0.03417 against 0.03677 for the reference candidate. Exact values and every trial are recorded in the local study database and manifest.

On outer validation, equal-cell relative MAE improvements versus zero return were approximately +0.48% for optimized XGBoost and +0.31% for optimized LightGBM, compared with −2.37% and −1.88% for their original Phase 6 counterparts. The historical mean baseline achieved +1.03%. These are descriptive comparisons on 2022–2024, with overlapping targets. They do not establish statistical significance or final-test performance.

Both selected configurations use the minimum permitted tree count and learning rates near the lower search limit. The private report shows the five leading trials and their parameters. One seed and one fixed inner period cannot establish hyperparameter stability. Longer-horizon outer validation errors exceeded in-sample training errors for both families. The report also breaks down results by stock, horizon, validation year and a descriptive high-volatility subset.

## Reproduce and inspect

```powershell
uv sync --locked
uv run --locked python -m src.optimization.run
uv run --locked python -m src.optimization.report
```

The pipeline requires the private Phase 5–7 forecast artifacts for a complete report. Every outer fold checks its origins, maturity dates, actual returns and origin prices against Phase 5. The report validates all eight model families on identical origins.

Each execution stores an Optuna SQLite study database, complete trial summaries, selection manifest, forecast and metric Parquet files, and 36 model artifacts in `data/optimization/runs/<id>/`. The manifest records the source snapshot, feature-configuration hash, ordered-feature-list hash, search space, seed, study scores and selected parameters. A latest pointer changes only after the full run completes. The existing local MLflow store tracks each trial's parameters, objective, status, seed, duration and inner cells, and every outer model's metrics and artifact. Re-execution creates additional studies and MLflow runs.

The private report is written to `reports/generated/phase-8-findings.md`. Model files contain executable serialization and should only be loaded from trusted local storage. Retrospective corporate-action adjustments, uncertain historical publication times, a small selected universe and dependent overlapping targets limit interpretation. The 2025 holdout remains reserved.
