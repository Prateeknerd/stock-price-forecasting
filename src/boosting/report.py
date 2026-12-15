"""Write a private comparison of baseline and boosted validation forecasts."""

import json
from pathlib import Path

import pandas as pd

from marketdata.sample import ROOT


def render(root: Path = ROOT) -> Path:
    root = Path(root)
    baseline = root / "data/baselines"
    output_root = root / "data/boosting"
    run_id = (output_root / "latest.txt").read_text().strip()
    if len(run_id) != 32 or any(c not in "0123456789abcdef" for c in run_id):
        raise ValueError("Invalid boosting run identifier")
    boosting = output_root / "runs" / run_id
    baseline_metrics = pd.read_parquet(baseline / "validation_metrics.parquet")
    boosted_metrics = pd.read_parquet(boosting / "validation_metrics.parquet")
    both = pd.concat([baseline_metrics, boosted_metrics], ignore_index=True)
    columns = [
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
    yearly = both.sort_values(["ticker", "horizon", "year", "model"])[columns].round(6)
    grouped = (
        both.groupby(["ticker", "horizon", "model"], as_index=False)[
            ["return_mae", "return_rmse", "directional_accuracy", "relative_mae_improvement"]
        ]
        .mean()
        .round(5)
    )
    aggregate = (
        both.groupby("model")[
            ["relative_mae_improvement", "training_seconds", "batch_inference_seconds"]
        ]
        .mean()
        .round(6)
    )
    generalization = (
        boosted_metrics.groupby(["model", "horizon"])[["training_mae", "return_mae"]]
        .mean()
        .round(6)
    )
    selection = json.loads((boosting / "selection.json").read_text())
    selected = pd.DataFrame(
        [
            {
                "model_stock_horizon": k,
                "configuration": v["selected"],
                "parameters": str(v["config"]),
            }
            for k, v in selection.items()
        ]
    )
    forecasts = pd.concat(
        [
            pd.read_parquet(baseline / "validation_forecasts.parquet"),
            pd.read_parquet(boosting / "validation_forecasts.parquet"),
        ]
    )
    regime = []
    for horizon in (1, 5, 20):
        subset = forecasts[forecasts.horizon == horizon]
        threshold = subset.volatility_20.quantile(0.8)
        subset = subset[subset.volatility_20 >= threshold].copy()
        subset["abs_error"] = abs(subset.predicted_return - subset.actual_return)
        for model, group in subset.groupby("model"):
            regime.append(
                {
                    "horizon": horizon,
                    "model": model,
                    "observations": len(group),
                    "high_volatility_mae": group.abs_error.mean(),
                }
            )
    text = [
        "# Boosted forecasting — validation findings",
        "",
        "This report covers 2022–2024 validation only. All models use identical eligible",
        "stock, origin and horizon combinations, with training labels purged by maturity.",
        "The fixed source snapshot and the SPY correction match the baseline study.",
        "",
        "Two configurations per family were selected on purged 2019–2021 inner folds.",
        "Selections were frozen for all outer folds. Model settings and limitations are",
        "recorded in the boosting methodology.",
        "",
        selected.to_markdown(index=False),
        "",
        "## Mean results by stock and horizon",
        "",
        "Values are equal-year averages. Return errors are cumulative log-return units.",
        "Improvement is computed per year as 1 − model return MAE / zero-model return MAE.",
        "",
        grouped.to_markdown(index=False),
        "",
        "## Aggregate comparison",
        "",
        "Each of the 18 stock–horizon–year cells receives equal weight. Durations are",
        "local wall-clock seconds for training and batch inference respectively.",
        "",
        aggregate.to_markdown(),
        "",
        "## Training versus validation",
        "",
        "Training MAE is measured in sample on each fitted training window. These",
        "averages describe fit and generalization gaps without measuring significance.",
        "",
        generalization.to_markdown(),
        "",
        "## Volatility conditions",
        "",
        "The subset is the top 20% of trailing 20-session volatility across stocks and",
        "validation years for each horizon. Thresholds are descriptive after inspection.",
        "",
        pd.DataFrame(regime).round(5).to_markdown(index=False),
        "",
        "## Results by year",
        "",
        "Price errors are expressed in adjusted price units and remain separated by stock.",
        "",
        yearly.to_markdown(index=False),
        "",
        "Overlapping multi-session outcomes and common market movements induce dependence.",
        "Retrospective adjustments and unknown original publication times limit simulation.",
        "The held-out 2025 test has not been used.",
        "",
    ]
    path = root / "reports/generated/phase-6-findings.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(text), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(render())
