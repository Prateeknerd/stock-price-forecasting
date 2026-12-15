"""Generate a private, reproducible validation report from stored forecasts."""

import json
from pathlib import Path

import pandas as pd

from marketdata.sample import ROOT


def render(root: Path = ROOT) -> Path:
    root = Path(root)
    folder = root / "data/baselines"
    metrics = pd.read_parquet(folder / "validation_metrics.parquet")
    forecasts = pd.read_parquet(folder / "validation_forecasts.parquet")
    selection = json.loads((folder / "selection.json").read_text())
    yearly = metrics.sort_values(["ticker", "horizon", "year", "model"]).copy()
    yearly = yearly[
        [
            "ticker",
            "horizon",
            "year",
            "model",
            "n",
            "return_mae",
            "return_rmse",
            "price_mae",
            "price_rmse",
            "directional_accuracy",
            "relative_mae_improvement",
            "training_seconds",
            "batch_inference_seconds",
        ]
    ].round(5)
    grouped = (
        metrics.groupby(["ticker", "horizon", "model"], as_index=False)[
            ["return_mae", "return_rmse", "directional_accuracy", "relative_mae_improvement"]
        ]
        .mean()
        .round(5)
    )
    aggregate = metrics.groupby("model")[
        ["relative_mae_improvement", "training_seconds", "batch_inference_seconds"]
    ].mean()
    regime = []
    for horizon in (1, 5, 20):
        subset = forecasts[forecasts.horizon == horizon]
        threshold = subset.volatility_20.quantile(0.8)
        volatile = subset[subset.volatility_20 >= threshold].copy()
        volatile["absolute_error"] = abs(volatile.actual_return - volatile.predicted_return)
        for model, group in volatile.groupby("model"):
            regime.append(
                {
                    "horizon": horizon,
                    "model": model,
                    "top_20pct_volatility_mae": group.absolute_error.mean(),
                    "observations": len(group),
                }
            )
    errors = forecasts.copy()
    errors["absolute_return_error"] = abs(errors.predicted_return - errors.actual_return)
    largest = errors.nlargest(10, "absolute_return_error")[
        ["ticker", "trading_date", "horizon", "model", "absolute_return_error"]
    ]
    alphas = pd.DataFrame(
        [{"stock_horizon": k, "selected_alpha": v["alpha"]} for k, v in selection.items()]
    )
    content = f"""# Baseline financial forecasting — validation findings

All results below concern 2022–2024 validation forecasts. Initial training uses 2016–2021,
with expanding annual refits. Predictions are evaluated on matching eligible ticker, origin and
horizon intersections. The 2025 period was excluded in the source query. The source remains a
retrospectively adjusted snapshot, with SPY reconciliation documented separately.

Ridge uses training-only median imputation, standardization and Ridge regression. Each stock
and horizon has its own model. A fixed search over 0.1, 10 and 1000 used equally weighted
purged annual inner folds from 2019–2021. The selected value was frozen for all validation
years.

{alphas.to_markdown(index=False)}

The historical-mean prediction equals the horizon multiplied by the average one-session log
return from eligible training origins. Zero-return predictions have a direction of zero. They
match only a realized exactly flat return.

## Equal-year averages by stock and horizon

Return errors are cumulative log-return units. The improvement is 1 − MAE(model)/MAE(zero)
calculated within each ticker, horizon and year, then averaged equally over years.

{grouped.to_markdown(index=False)}

## Aggregate comparison

The aggregate gives equal weight to all 18 ticker–horizon–year cells. Durations in seconds
measure training and batch inference separately in this local run.

{aggregate.round(6).to_markdown()}

## Validation-year detail

Price errors are in snapshot-adjusted price units and are shown separately for each stock. They
are not averaged across assets.

{yearly.to_markdown(index=False)}

## Volatility and error inspection

The high-volatility subset is the top 20% of 20-session trailing annualized volatility within
each horizon across both stocks and validation years. The threshold is descriptive and selected
after observing the validation period.

{pd.DataFrame(regime).round(5).to_markdown(index=False)}

Largest individual absolute return errors among model forecasts:

{largest.to_markdown(index=False)}

Overlapping multi-session targets and repeated model forecasts are dependent. These descriptive
comparisons provide no test of statistical significance. Retrospective corporate-action
adjustments and unknown historical publication times limit point-in-time interpretation. Ridge
hyperparameters were selected on inner training folds and these validation results have
informed error analysis; 2025 remains the final held-out evaluation.
"""
    report = root / "reports/generated/phase-5-findings.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(content, encoding="utf-8")
    return report


if __name__ == "__main__":
    print(render())
