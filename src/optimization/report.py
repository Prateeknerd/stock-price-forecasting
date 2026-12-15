"""Compare nested-study selections against all saved validation forecasts."""

import json
from pathlib import Path

import pandas as pd

from marketdata.sample import ROOT
from src.baselines.models import metrics


def current(folder: Path) -> Path:
    identity = (folder / "latest.txt").read_text().strip()
    if len(identity) != 32 or any(c not in "0123456789abcdef" for c in identity):
        raise ValueError("Invalid run identifier")
    return folder / "runs" / identity


def render(root: Path = ROOT) -> Path:
    root = Path(root)
    baseline = root / "data/baselines"
    boosting = current(root / "data/boosting")
    sequence = current(root / "data/sequence")
    optimized = current(root / "data/optimization")
    manifest = json.loads((optimized / "manifest.json").read_text())
    data = pd.concat(
        [
            pd.read_parquet(baseline / "validation_forecasts.parquet"),
            pd.read_parquet(boosting / "validation_forecasts.parquet"),
            pd.read_parquet(sequence / "validation_forecasts.parquet"),
            pd.read_parquet(optimized / "validation_forecasts.parquet"),
        ],
        ignore_index=True,
    )
    keys = ["ticker", "trading_date", "horizon"]
    if data.duplicated(keys + ["model"]).any():
        raise ValueError("Duplicate model forecasts")
    grouped = data.groupby(keys)
    if not grouped.model.nunique().eq(8).all():
        raise ValueError("Model forecast origins are not identical")
    if (
        grouped.actual_return.nunique().gt(1).any()
        or grouped.maturity.nunique().gt(1).any()
        or grouped.origin_price.nunique().gt(1).any()
    ):
        raise ValueError("Compared targets, maturities or origin prices differ")
    if data.maturity.max() >= pd.Timestamp("2025-01-01"):
        raise ValueError("Held-out outcomes entered report")
    rows = []
    for (ticker, horizon, year, model), frame in data.groupby(
        ["ticker", "horizon", data.trading_date.dt.year, "model"]
    ):
        rows.append(
            {"ticker": ticker, "horizon": horizon, "year": year, "model": model, **metrics(frame)}
        )
    table = pd.DataFrame(rows)
    naive = table[table.model == "zero"][["ticker", "horizon", "year", "return_mae"]]
    naive = naive.rename(columns={"return_mae": "naive_mae"})
    table = table.merge(naive, on=["ticker", "horizon", "year"], validate="many_to_one")
    if table.naive_mae.eq(0).any():
        raise ValueError("Zero naive error prevents relative comparison")
    table["relative_improvement"] = 1 - table.return_mae / table.naive_mae
    aggregate = table.groupby("model")[["relative_improvement", "return_mae"]].mean().round(5)
    pairs = (
        table.groupby(["ticker", "horizon", "model"], as_index=False)[
            ["return_mae", "return_rmse", "directional_accuracy", "relative_improvement"]
        ]
        .mean()
        .round(5)
    )
    yearly = (
        table.sort_values(["ticker", "horizon", "year", "model"])
        .drop(columns=["naive_mae"])
        .round(5)
    )
    outer = pd.read_parquet(optimized / "validation_metrics.parquet")
    gap = (
        outer.groupby(["model", "horizon"])[["training_mae", "return_mae", "training_seconds"]]
        .mean()
        .round(5)
    )
    selected = []
    for family, study in manifest["selection"].items():
        selected.append(
            {
                "family": family,
                "best_trial": study["best_trial"],
                "reference_inner_mae": study["reference_trial_mae"],
                "best_inner_mae": study["inner_mae"],
                "parameters": str(study["params"]),
            }
        )
    trials = []
    for family, study in manifest["selection"].items():
        for trial in study["trials"]:
            trials.append({"family": family, **trial})
    trial_frame = pd.DataFrame(trials)
    timing = trial_frame.groupby("family")["duration_seconds"].sum().round(2)
    top = trial_frame.sort_values("value").groupby("family").head(5).copy()
    top["params"] = top.params.map(str)
    top = top[["family", "number", "value", "params"]].round(6)
    regime = []
    for horizon in (1, 5, 20):
        subset = data[data.horizon == horizon]
        cutoff = subset.volatility_20.quantile(0.8)
        subset = subset[subset.volatility_20 >= cutoff].copy()
        subset["error"] = abs(subset.predicted_return - subset.actual_return)
        for model, frame in subset.groupby("model"):
            regime.append(
                {
                    "horizon": horizon,
                    "model": model,
                    "n": len(frame),
                    "high_volatility_mae": frame.error.mean(),
                }
            )
    lines = [
        "# Controlled hyperparameter optimization — validation findings",
        "",
        "Two shared-configuration studies used 20 trials each on purged 2019–2021 folds.",
        "The objective is mean return MAE over 18 equally weighted stock–horizon–year cells.",
        "Longer horizons have larger numerical errors and therefore greater influence.",
        "Trial 0 is the shared conservative Phase 6 candidate. The 2022–2024 outer results",
        "were not used to select trial parameters. The 2025 period remains held out.",
        "",
        "## Inner study results",
        "",
        pd.DataFrame(selected).to_markdown(index=False),
        "",
        "The five lowest-scoring trials in each family show the parameter diversity",
        "within this single search. Both winners use the minimum permitted tree count.",
        "A single seed cannot establish selection stability.",
        "",
        top.to_markdown(index=False),
        "",
        "Total measured model fitting and inner evaluation time by study, in seconds:",
        "",
        timing.to_markdown(),
        "",
        "## Outer validation aggregate",
        "",
        "Relative improvement is calculated per cell against zero return, then averaged",
        "equally across all 18 cells. All eight models use identical forecast origins.",
        "",
        aggregate.to_markdown(),
        "",
        "## Stock and horizon averages",
        "",
        pairs.to_markdown(index=False),
        "",
        "## Training versus validation",
        "",
        "The outer training errors are in-sample and averaged by horizon. Differences",
        "between training and validation periods can also reflect changing market regimes.",
        "",
        gap.to_markdown(),
        "",
        "## High-volatility subset",
        "",
        "This descriptive subset contains the top 20% of trailing 20-session volatility",
        "within each horizon across both stocks and all validation years.",
        "",
        pd.DataFrame(regime).round(5).to_markdown(index=False),
        "",
        "## Results by validation year",
        "",
        "Price errors are in adjusted price units and remain separated by stock.",
        "",
        yearly.to_markdown(index=False),
        "",
        "## Limitations",
        "",
        "Each family has one shared configuration selected once within the initial",
        "training period. Stability under repeated search seeds or alternative inner",
        "periods has not been established. Multiple trials and overlapping horizons",
        "make apparent improvements uncertain. Retrospective corporate-action",
        "adjustments and unknown historical publication times limit the simulation.",
        "",
    ]
    report = root / "reports/generated/phase-8-findings.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(render())
