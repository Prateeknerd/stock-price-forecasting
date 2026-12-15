"""Compare all models on the LSTM's common forecast origins."""

import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from marketdata.sample import ROOT
from src.baselines.models import metrics


def render(root: Path = ROOT):
    root = Path(root)
    seqroot = root / "data/sequence"
    run_id = (seqroot / "latest.txt").read_text().strip()
    if len(run_id) != 32 or any(c not in "0123456789abcdef" for c in run_id):
        raise ValueError("Invalid sequence run identifier")
    folder = seqroot / "runs" / run_id
    broot = root / "data/boosting"
    bid = (broot / "latest.txt").read_text().strip()
    if len(bid) != 32 or any(c not in "0123456789abcdef" for c in bid):
        raise ValueError("Invalid boosting run identifier")
    forecast = pd.concat(
        [
            pd.read_parquet(root / "data/baselines/validation_forecasts.parquet"),
            pd.read_parquet(broot / "runs" / bid / "validation_forecasts.parquet"),
            pd.read_parquet(folder / "validation_forecasts.parquet"),
        ],
        ignore_index=True,
    )
    sequential = forecast[forecast.model == "lstm"]
    keys = sequential[["ticker", "trading_date", "horizon"]]
    if keys.duplicated().any():
        raise ValueError("Duplicate LSTM forecast origin")
    aligned = forecast.merge(keys, on=["ticker", "trading_date", "horizon"], validate="many_to_one")
    if not aligned.groupby(["ticker", "trading_date", "horizon"]).model.nunique().eq(6).all():
        raise ValueError("Incomplete comparison on LSTM origins")
    identity = aligned.groupby(["ticker", "trading_date", "horizon"])
    if (
        identity.actual_return.nunique().gt(1).any()
        or identity.maturity.nunique().gt(1).any()
        or identity.origin_price.nunique().gt(1).any()
    ):
        raise ValueError("Compared outcomes, maturities or origin prices differ")
    rows = []
    grouped = aligned.groupby(["ticker", "horizon", aligned.trading_date.dt.year, "model"])
    for (ticker, horizon, year, name), data in grouped:
        rows.append(
            {"ticker": ticker, "horizon": horizon, "year": year, "model": name, **metrics(data)}
        )
    table = pd.DataFrame(rows)
    naive = table[table.model == "zero"][["ticker", "horizon", "year", "return_mae"]]
    naive = naive.rename(columns={"return_mae": "naive_mae"})
    table = table.merge(naive, on=["ticker", "horizon", "year"], validate="many_to_one")
    if table.naive_mae.eq(0).any():
        raise ValueError("Zero baseline MAE")
    table["relative_improvement"] = 1 - table.return_mae / table.naive_mae
    aggregate = table.groupby("model")[["relative_improvement", "return_mae"]].mean().round(5)
    by_pair = (
        table.groupby(["ticker", "horizon", "model"], as_index=False)[
            ["relative_improvement", "return_mae", "return_rmse", "directional_accuracy"]
        ]
        .mean()
        .round(5)
    )
    details = table.sort_values(["ticker", "horizon", "year", "model"]).round(5)
    summary = pd.read_parquet(folder / "validation_metrics.parquet")
    histories = json.loads((folder / "histories.json").read_text())
    reportdir = root / "reports/generated"
    reportdir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, layout="constrained")
    for row, ticker in enumerate(("AAPL", "MSFT")):
        for col, horizon in enumerate((1, 5, 20)):
            ax = axes[row, col]
            for year, color in zip(
                (2022, 2023, 2024), ("#007f86", "#a34c25", "#4e5d9e"), strict=True
            ):
                curve = pd.DataFrame(histories[f"{ticker}_{horizon}_{year}"]["inner"])
                ax.plot(curve.epoch, curve.inner_mae, color=color, label=f"outer {year}")
                ax.plot(curve.epoch, curve.train_mae, color=color, linestyle="--", alpha=0.7)
            ax.set_title(f"{ticker} · {horizon} sessions")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("MAE in log-return units")
            ax.grid(alpha=0.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Early stopping curves · solid inner validation, dashed inner training")
    fig.savefig(reportdir / "phase-7-learning-curves.png", dpi=150)
    plt.close(fig)
    regime = []
    for h in (1, 5, 20):
        subset = aligned[aligned.horizon == h]
        cutoff = subset.volatility_20.quantile(0.8)
        subset = subset[subset.volatility_20 >= cutoff].copy()
        subset["absolute_error"] = abs(subset.predicted_return - subset.actual_return)
        for name, group in subset.groupby("model"):
            regime.append(
                {
                    "horizon": h,
                    "model": name,
                    "n": len(group),
                    "high_volatility_mae": group.absolute_error.mean(),
                }
            )
    text = [
        "# LSTM financial forecasting — validation findings",
        "",
        "All comparisons use the intersection of the 30-session LSTM origin windows",
        "and each earlier model's saved predictions. The 2025 test is excluded.",
        "",
        "## Aggregate results",
        "",
        "Equal weight is assigned to each stock–horizon–year cell. Relative improvement",
        "is 1 − model return MAE / zero-return MAE within each cell.",
        "",
        aggregate.to_markdown(),
        "",
        "## Stock and horizon averages",
        "",
        by_pair.to_markdown(index=False),
        "",
        "## Fold results",
        "",
        "Price errors are in adjusted price units and are not averaged across stocks.",
        "",
        details.drop(columns=["naive_mae"]).to_markdown(index=False),
        "",
        "## Stopping and training",
        "",
        summary[
            [
                "ticker",
                "horizon",
                "year",
                "selected_epoch",
                "baseline_origins",
                "sequence_origins",
                "training_mae",
                "return_mae",
                "training_seconds",
            ]
        ]
        .round(5)
        .to_markdown(index=False),
        "",
        "Inner stopping curves use purged chronological folds. Final models are",
        "reinitialized and trained for the selected number of epochs on the outer training set.",
        "",
        "![Learning curves](phase-7-learning-curves.png)",
        "",
        "## High-volatility subset",
        "",
        "The top 20% of trailing volatility in each horizon is a descriptive validation subset.",
        "",
        pd.DataFrame(regime).round(5).to_markdown(index=False),
        "",
        "Results are descriptive and horizons overlap. Later-adjusted source data and unknown",
        "historical publication times limit the point-in-time interpretation.",
        "",
    ]
    report = reportdir / "phase-7-findings.md"
    report.write_text("\n".join(text), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(render())
