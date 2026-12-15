"""Render the frozen forecast-quality backtest and dependence-aware comparisons."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from marketdata.archive import digest
from marketdata.sample import ROOT
from src.final.backtest import historical
from src.final.statistics import comparisons


def render(root: Path = ROOT):
    root = Path(root)
    final = root / "data/final"
    if not (final / "test_complete").exists():
        raise ValueError("Final evaluation has not completed")
    manifest = json.loads((final / "manifest.json").read_text())
    scores = pd.read_parquet(final / "test_metrics.parquet")
    data = historical(root)
    test = data[data.period == "test"].copy()
    check = test.groupby(["ticker", "trading_date", "horizon"])
    if not check.model.nunique().eq(8).all() or check.actual_return.nunique().gt(1).any():
        raise ValueError("Test forecasts are not aligned")
    bootstrap = comparisons(test)
    bootstrap.to_parquet(final / "paired_bootstrap.parquet", index=False)
    validate = data[data.period == "validation"].copy()
    validate["year"] = validate.trading_date.dt.year
    grouped = []
    for (ticker, horizon, year, model), frame in validate.groupby(
        ["ticker", "horizon", "year", "model"]
    ):
        grouped.append(
            {
                "ticker": ticker,
                "horizon": horizon,
                "year": year,
                "model": model,
                "mae": (frame.predicted_return - frame.actual_return).abs().mean(),
            }
        )
    vals = pd.DataFrame(grouped)
    naive = vals[vals.model == "zero"][["ticker", "horizon", "year", "mae"]]
    vals = vals.merge(
        naive.rename(columns={"mae": "zero_mae"}),
        on=["ticker", "horizon", "year"],
        validate="many_to_one",
    )
    vals["relative"] = 1 - vals.mae / vals.zero_mae
    validation_summary = vals.groupby("model").relative.mean()
    test_summary = scores.groupby("model").relative_mae_improvement.mean()
    generalization = pd.concat([validation_summary, test_summary], axis=1)
    generalization.columns = ["validation_relative_improvement", "test_relative_improvement"]
    generalization["validation_rank"] = generalization.validation_relative_improvement.rank(
        ascending=False, method="min"
    ).astype(int)
    generalization["test_rank_descriptive"] = generalization.test_relative_improvement.rank(
        ascending=False, method="min"
    ).astype(int)
    detail = scores.sort_values(["ticker", "horizon", "model"])[
        [
            "ticker",
            "horizon",
            "model",
            "n",
            "return_mae",
            "return_rmse",
            "price_mae",
            "price_rmse",
            "directional_accuracy",
            "relative_mae_improvement",
        ]
    ].round(5)
    data["absolute_error"] = data.error.abs()
    figures = root / "reports/generated"
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for ticker, color in (("AAPL", "#006d77"), ("MSFT", "#a34c22")):
        rows = data[(data.ticker == ticker) & (data.horizon == 20) & (data.model == "mean")]
        axes[0, 0].plot(
            rows.trading_date, rows.actual_return, alpha=0.45, color=color, label=ticker
        )
        axes[0, 0].plot(rows.trading_date, rows.predicted_return, linestyle="--", color=color)
        axes[0, 1].plot(rows.trading_date, rows.actual_price, alpha=0.45, color=color, label=ticker)
        axes[0, 1].plot(rows.trading_date, rows.predicted_price, linestyle="--", color=color)
        axes[1, 0].plot(rows.trading_date, rows.error, alpha=0.7, color=color, label=ticker)
        rolling = rows.absolute_error.rolling(20, min_periods=20).mean()
        axes[1, 1].plot(rows.trading_date, rolling, color=color, label=ticker)
    for ax in axes.flat:
        ax.axvline(pd.Timestamp("2025-01-01"), color="black", linestyle=":", alpha=0.6)
        ax.grid(alpha=0.2)
    axes[0, 0].set(title="20-session return · actual solid, forecast dashed", ylabel="Log return")
    axes[0, 1].set(title="20-session adjusted price · actual and forecast", ylabel="Adjusted USD")
    axes[1, 0].set(title="Forecast error", ylabel="Predicted − actual log return")
    axes[1, 1].set(
        title="Rolling MAE over 20 evaluated origins", ylabel="Absolute log-return error"
    )
    for ax in axes.flat:
        ax.legend(fontsize=8)
    fig.suptitle("Historical-mean model · dotted line marks the held-out period")
    fig.savefig(figures / "phase-9-forecast-history.png", dpi=150)
    plt.close(fig)
    matrix = scores.pivot(
        index="model", columns=["ticker", "horizon"], values="relative_mae_improvement"
    )
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    limit = max(abs(matrix.to_numpy().min()), abs(matrix.to_numpy().max()), 0.01)
    image = ax.imshow(matrix * 100, cmap="RdYlGn", vmin=-limit * 100, vmax=limit * 100)
    ax.set_xticks(range(len(matrix.columns)), [f"{t} · {h}" for t, h in matrix.columns])
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.set_title("2025 relative return-MAE improvement by stock and horizon (%)")
    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            ax.text(j, i, f"{100 * matrix.iloc[i, j]:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="% versus zero return")
    fig.savefig(figures / "phase-9-model-comparison.png", dpi=150)
    plt.close(fig)
    thresholds = manifest["volatility_regime"]["per_ticker"]
    test["absolute_error"] = test.error.abs()
    test["regime"] = np.where(test.volatility_20 >= test.ticker.map(thresholds), "high", "other")
    regimes = (
        test.groupby(["ticker", "horizon", "regime", "model"])
        .agg(n=("absolute_error", "size"), return_mae=("absolute_error", "mean"))
        .reset_index()
        .round(5)
    )
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained", sharey=True)
    for ax, ticker in zip(axes, ("AAPL", "MSFT"), strict=True):
        subset = regimes[(regimes.ticker == ticker) & (regimes.horizon == 20)]
        pivot = subset.pivot(index="model", columns="regime", values="return_mae")
        pivot.plot.bar(ax=ax, color=["#b65c35", "#4d7f84"])
        ax.set(title=f"{ticker} · 20-session MAE", ylabel="Log-return MAE", xlabel="")
        ax.tick_params(axis="x", rotation=55)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("2025 performance by pre-frozen volatility regime")
    fig.savefig(figures / "phase-9-volatility-regimes.png", dpi=150)
    plt.close(fig)
    errors = test.assign(absolute_error=(test.predicted_return - test.actual_return).abs())
    largest = errors.nlargest(10, "absolute_error")[
        ["ticker", "horizon", "model", "trading_date", "maturity", "error"]
    ]
    bias = (
        test.groupby(["ticker", "horizon", "model"])
        .error.mean()
        .rename("mean_signed_error")
        .reset_index()
    )
    lines = [
        "# Frozen final evaluation and historical forecast backtest",
        "",
        "The pre-frozen 2025 evaluation uses one pre-year fit per stock and horizon.",
        "All eight model families use identical origins, and labels mature within 2025.",
        "Values are retrospective forecast-quality measurements, not live forecasts.",
        "",
        "## Frozen configuration",
        "",
        f"Snapshot SHA-256: `{manifest['snapshot_sha256']}`",
        f"Manifest SHA-256: `{digest(final / 'manifest.json')}`",
        "The manifest records all candidate settings, LSTM epochs, features, seeds,",
        "model hashes, dates, software versions, code hashes and the evaluation policy.",
        "",
        "Historical mean was the leading model by the pre-existing validation aggregate.",
        "Zero return is the simplest baseline. Neither decision uses 2025 results.",
        "",
        "## Validation and final-test comparison",
        "",
        "Validation averages 18 stock–horizon–year relative-MAE cells. Test averages six",
        "stock–horizon cells. Test ranks are descriptive and do not select a model.",
        "",
        generalization.round(5).to_markdown(),
        "",
        "## 2025 results by stock and horizon",
        "",
        "Return errors are cumulative log-return units. Adjusted-price errors stay",
        "separate by asset. Direction matches require equal signs including zero.",
        "",
        detail.to_markdown(index=False),
        "",
        "## Historical forecast quality",
        "",
        "![Forecast history](phase-9-forecast-history.png)",
        "",
        "![Comparison](phase-9-model-comparison.png)",
        "",
        "## Volatility conditions",
        "",
        "High volatility uses the 80th percentile of each stock's 2022–2024 trailing",
        "20-session volatility. Thresholds were frozen before the holdout was opened.",
        "",
        "![Volatility regimes](phase-9-volatility-regimes.png)",
        "",
        regimes.to_markdown(index=False),
        "",
        "## Forecast-error bias",
        "",
        bias.round(5).to_markdown(index=False),
        "",
        "## Largest absolute return errors",
        "",
        largest.assign(error=largest.error.round(5)).to_markdown(index=False),
        "",
        "## Paired block-bootstrap intervals",
        "",
        "Differences are model absolute error minus zero-model absolute error. Intervals",
        "use 2,000 circular moving-block resamples at lengths 20 and 60 sessions.",
        "These intervals are exploratory and unadjusted for multiple comparisons.",
        "",
        bootstrap.round(6).to_markdown(index=False),
        "",
        "## Limitations",
        "",
        "Overlapping horizons create dependent errors. Retrospective corporate-action",
        "adjustments and unknown original data-publication times prevent a fully",
        "point-in-time historical simulation. This small, retrospectively selected",
        "two-stock universe does not represent the market. Predictions are hypothetical",
        "historical research forecasts and do not measure actual investment performance.",
        "",
    ]
    report = figures / "phase-9-findings.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(render())
