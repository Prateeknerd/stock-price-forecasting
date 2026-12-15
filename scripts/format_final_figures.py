"""Re-render two frozen-result charts with legible axis labels."""

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def render():
    directory = ROOT / "reports/generated"
    data = pd.read_parquet(ROOT / "data/final/historical_forecasts.parquet")
    data["absolute_error"] = data.error.abs()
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
        axes[1, 1].plot(
            rows.trading_date, rows.absolute_error.rolling(20).mean(), color=color, label=ticker
        )
    titles = [
        "20-session return · actual solid, forecast dashed",
        "20-session adjusted price · actual solid, forecast dashed",
        "Forecast error",
        "Rolling MAE over 20 evaluated origins",
    ]
    labels = ["Log return", "Adjusted USD", "Predicted − actual log return", "Absolute log error"]
    for ax, title, label in zip(axes.flat, titles, labels, strict=True):
        ax.axvline(pd.Timestamp("2025-01-01"), color="black", linestyle=":", alpha=0.6)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set(title=title, ylabel=label)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Historical-mean model · dotted line marks the held-out period")
    fig.savefig(directory / "phase-9-forecast-history.png", dpi=150)
    plt.close(fig)
    scores = pd.read_parquet(ROOT / "data/final/test_metrics.parquet")
    matrix = scores.pivot(
        index="model", columns=["ticker", "horizon"], values="relative_mae_improvement"
    )
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    limit = max(abs(matrix.to_numpy().min()), abs(matrix.to_numpy().max()), 0.01)
    image = ax.imshow(
        matrix * 100, cmap="RdYlGn", vmin=-limit * 100, vmax=limit * 100, aspect="auto"
    )
    ax.set_xticks(range(len(matrix.columns)), [f"{t}\n{h} sessions" for t, h in matrix.columns])
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.set_title("2025 relative return-MAE improvement (%)")
    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            ax.text(j, i, f"{100 * matrix.iloc[i, j]:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="% versus zero return")
    fig.savefig(directory / "phase-9-model-comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    render()
