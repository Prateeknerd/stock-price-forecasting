"""Summarize empirical intervals and frozen-tree explanations."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import shap

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from marketdata.sample import ROOT
from src.uncertainty.intervals import interval_scores


def metrics_for(data):
    scored = data.join(interval_scores(data))
    scored["year"] = scored.trading_date.dt.year
    return scored


def summarize(scored, fields):
    return scored.groupby(fields, as_index=False).agg(
        n=("covered", "size"),
        coverage=("covered", "mean"),
        mean_log_width=("return_width", "mean"),
        mean_price_width=("price_width", "mean"),
        winkler=("winkler_score", "mean"),
    )


def render(root: Path = ROOT):
    root = Path(root)
    directory = root / "data/uncertainty"
    if not (directory / "supplementary_complete").exists():
        raise ValueError("Supplementary evaluation has not completed")
    historical = pd.read_parquet(directory / "validation_intervals.parquet")
    supplementary = pd.read_parquet(directory / "supplementary_intervals.parquet")
    scored = metrics_for(pd.concat([historical, supplementary], ignore_index=True))
    outputs = root / "reports/generated"
    outputs.mkdir(parents=True, exist_ok=True)
    freeze = json.loads((directory / "freeze.json").read_text())
    original = json.loads((root / "data/final/manifest.json").read_text())
    thresholds = original["volatility_regime"]["per_ticker"]
    scored["regime"] = np.where(
        scored.volatility_20 >= scored.ticker.map(thresholds), "high", "other"
    )
    summary = summarize(scored, ["period", "level", "model"])
    detail = summarize(scored, ["period", "ticker", "horizon", "model", "level"])
    years = summarize(scored, ["year", "level", "model"])
    regimes = summarize(scored, ["period", "regime", "level", "model"])
    explain = root / "data/explainability"
    contributions = pd.read_parquet(explain / "contributions.parquet")
    observations = pd.read_parquet(explain / "observations.parquet")
    meta = json.loads((explain / "metadata.json").read_text())
    contributions["year"] = contributions.trading_date.dt.year
    importance = (
        contributions.assign(absolute=lambda x: x.shap_value.abs())
        .groupby(["model", "ticker", "horizon", "feature"], as_index=False)
        .absolute.mean()
    )
    top = (
        importance.sort_values("absolute", ascending=False)
        .groupby(["model", "ticker", "horizon"], sort=True)
        .head(5)
    )
    yearly = (
        contributions.assign(absolute=lambda x: x.shap_value.abs())
        .groupby(["model", "ticker", "horizon", "year", "feature"])
        .absolute.mean()
        .unstack("year")
    )
    stability = []
    for key, group in yearly.groupby(level=["model", "ticker", "horizon"]):
        stability.append(
            {
                "model": key[0],
                "ticker": key[1],
                "horizon": key[2],
                "rank_corr_2022_2023": group[2022].corr(group[2023], method="spearman"),
                "rank_corr_2023_2024": group[2023].corr(group[2024], method="spearman"),
            }
        )

    example = contributions[
        (contributions.model == "optimized_xgboost")
        & (contributions.ticker == "AAPL")
        & (contributions.horizon == 5)
        & (contributions.year == 2024)
    ]
    date = example.trading_date.min()
    local = example[example.trading_date == date].copy()
    obs = observations[
        (observations.model == "optimized_xgboost")
        & (observations.ticker == "AAPL")
        & (observations.horizon == 5)
        & (observations.trading_date == date)
    ].iloc[0]
    explanation = shap.Explanation(
        values=local.shap_value.to_numpy(),
        base_values=float(obs.base),
        data=local.feature_value.to_numpy(),
        feature_names=local.feature.tolist(),
    )
    shap.plots.waterfall(explanation, max_display=12, show=False)
    plt.tight_layout()
    plt.savefig(outputs / "phase-10-local-waterfall.png", dpi=150, bbox_inches="tight")
    plt.close()
    sample = contributions[
        (contributions.model == "optimized_xgboost")
        & (contributions.ticker == "AAPL")
        & (contributions.horizon == 5)
    ]
    values = sample.pivot(index="trading_date", columns="feature", values="shap_value")
    data = sample.pivot(index="trading_date", columns="feature", values="feature_value")
    names = meta["features"]
    shap.summary_plot(values[names].to_numpy(), data[names], show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(outputs / "phase-10-shap-summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    comparison = importance.groupby(["model", "feature"], as_index=False).absolute.mean()
    top_features = comparison.groupby("feature").absolute.mean().nlargest(10).index
    pivot = (
        comparison[comparison.feature.isin(top_features)]
        .pivot(index="feature", columns="model", values="absolute")
        .loc[top_features]
        .sort_values("optimized_xgboost")
    )
    ax = pivot.plot.barh(figsize=(9, 5), color=["#347e86", "#a44f2b"])
    ax.set(
        xlabel="Mean absolute SHAP contribution (log return)",
        ylabel="",
        title="Frozen tree feature contributions across stocks and horizons",
    )
    ax.grid(axis="x", alpha=0.2)
    plt.tight_layout()
    plt.savefig(outputs / "phase-10-global-comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    agg = summary[(summary.period == "supplementary_2025") & (summary.level == 0.9)]
    chosen = agg[agg.model.isin(["zero", "mean", "optimized_xgboost", "optimized_lightgbm"])]
    ax = chosen.set_index("model").coverage.plot.bar(
        figsize=(8, 4), color="#347e86", title="Supplementary 2025 empirical coverage · nominal 90%"
    )
    ax.axhline(0.9, color="#a44f2b", linestyle="--")
    ax.set(ylabel="Empirical coverage", xlabel="", ylim=(0, 1.05))
    ax.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    plt.savefig(outputs / "phase-10-coverage.png", dpi=150, bbox_inches="tight")
    plt.close()
    sample = supplementary[
        (supplementary.ticker == "AAPL")
        & (supplementary.horizon == 5)
        & (supplementary.model == "mean")
    ]
    dates = sorted(sample.trading_date.unique())[:60]
    sample = sample[sample.trading_date.isin(dates)]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, layout="constrained")
    for level, alpha in ((0.95, 0.12), (0.9, 0.18), (0.8, 0.25)):
        block = sample[sample.level == level].sort_values("trading_date")
        for ax, lower, upper in (
            (axes[0], "lower_return", "upper_return"),
            (axes[1], "lower_price", "upper_price"),
        ):
            ax.fill_between(
                block.trading_date,
                block[lower],
                block[upper],
                color="#347e86",
                alpha=alpha,
                label=f"{int(level * 100)}%",
            )
    block = sample[sample.level == 0.9].sort_values("trading_date")
    axes[0].plot(block.trading_date, block.actual_return, color="#a44f2b", label="Actual")
    axes[0].plot(block.trading_date, block.predicted_return, color="#1b4650", label="Forecast")
    axes[1].plot(block.trading_date, block.actual_price, color="#a44f2b")
    axes[1].plot(block.trading_date, block.predicted_price, color="#1b4650")
    axes[0].set(ylabel="Cumulative log return", title="AAPL · 5 sessions · historical mean")
    axes[1].set(ylabel="Adjusted price", xlabel="Forecast origin")
    axes[0].legend(ncol=5, fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.savefig(outputs / "phase-10-prediction-intervals.png", dpi=150)
    plt.close(fig)

    lines = [
        "# Forecast uncertainty and tree explanations",
        "",
        "The frozen procedure uses a symmetric absolute-residual order statistic per",
        "stock, horizon and model. Historical intervals use only residuals matured before",
        "each origin, up to the latest 500, with at least 60. Supplementary 2025 intervals",
        "use a single fixed calibration set ending before the first 2025 origin.",
        "The 2025 period was previously examined for point-forecast evaluation.",
        "",
        f"Calibration SHA-256: `{freeze['calibration_sha256']}`",
        "",
        "## Empirical coverage and width",
        "",
        "Nominal levels are targets, not guarantees. Log widths and Winkler scores",
        "use cumulative-log-return units. Price widths use snapshot-adjusted price units.",
        "The aggregate below weights each available forecast equally.",
        "",
        summary.round(5).to_markdown(index=False),
        "",
        "![Coverage](phase-10-coverage.png)",
        "",
        "![Intervals](phase-10-prediction-intervals.png)",
        "",
        "## Results by stock, horizon and model",
        "",
        detail.round(5).to_markdown(index=False),
        "",
        "## Results by year",
        "",
        years.round(5).to_markdown(index=False),
        "",
        "## Results by volatility regime",
        "",
        "The pre-frozen Phase 9 stock-specific thresholds define high volatility.",
        "",
        regimes.round(5).to_markdown(index=False),
        "",
        "## Frozen tree explanations",
        "",
        "The final optimized trees were fitted through 2024. Explanations below apply",
        "those final models retrospectively to fixed pre-2025 input samples, including",
        "observations used for fitting. They are not historical out-of-sample forecasts.",
        "Tree-path-dependent SHAP uses training path counts as background.",
        "",
        "![SHAP summary](phase-10-shap-summary.png)",
        "",
        "![Global comparison](phase-10-global-comparison.png)",
        "",
        top.round(6).to_markdown(index=False),
        "",
        "## Feature-ranking stability",
        "",
        "Spearman correlations compare within-model mean-absolute-SHAP ranks for",
        "40 evenly spaced rows per validation year. Correlated inputs can redistribute",
        "attribution, and rankings do not identify causal effects.",
        "",
        pd.DataFrame(stability).round(4).to_markdown(index=False),
        "",
        "## Local example",
        "",
        f"Optimized XGBoost, AAPL, 5 sessions, origin {date:%Y-%m-%d}.",
        f"Base = {obs.base:.8f}, prediction = {obs.prediction:.8f},",
        f"additivity error = {obs.additivity_error:.2g} log-return units.",
        "",
        "![Local waterfall](phase-10-local-waterfall.png)",
        "",
        local[["feature", "feature_value", "shap_value"]]
        .sort_values("shap_value", key=lambda x: x.abs(), ascending=False)
        .head(12)
        .round(6)
        .to_markdown(index=False),
        "",
        "## Limitations",
        "",
        "Financial residuals are serially dependent and 5- and 20-session targets",
        "overlap. Coverage is empirical, can change with regime, and has no claimed",
        "distribution-free guarantee. Intervals are not guaranteed price ranges.",
        "SHAP allocations depend on model, sample, background and correlated features.",
        "These are model attributions, not financial causality or forecast skill.",
        "",
    ]
    report = outputs / "phase-10-findings.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(render())
