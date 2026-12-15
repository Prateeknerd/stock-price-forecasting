"""Fit frozen candidates exclusively on pre-2025 observations."""

import json
import time
from pathlib import Path

import exchange_calendars as xcals
import joblib
import numpy as np
import pandas as pd
import torch

from marketdata.sample import ROOT
from src.baselines.dataset import build_panel
from src.baselines.models import feature_list, ridge
from src.boosting.models import CONFIGS, ForecastModel
from src.boosting.models import estimator as original_estimator
from src.optimization.report import current
from src.optimization.search import estimator as tuned_estimator
from src.sequence.data import fit_scaler, scale_windows, sequences, split
from src.sequence.model import checkpoint, device_for, fit_model

FIRST_TEST_ORIGIN = pd.Timestamp("2025-01-02")
FAMILIES = (
    "zero",
    "mean",
    "ridge",
    "xgboost",
    "lightgbm",
    "optimized_xgboost",
    "optimized_lightgbm",
    "lstm",
)


def eligible(panel, ticker, horizon, features):
    frame = panel[panel.ticker == ticker]
    mask = frame[features].notna().all(axis=1) & frame[f"target_{horizon}"].notna()
    mask &= frame.trading_date < FIRST_TEST_ORIGIN
    mask &= frame[f"maturity_{horizon}"] < FIRST_TEST_ORIGIN
    result = frame[mask]
    if result.empty:
        raise ValueError("Empty eligible training set")
    return result


def train(root: Path = ROOT):
    root = Path(root)
    output = root / "data/final"
    if output.exists():
        raise FileExistsError("Final evaluation directory already exists")
    calendar = xcals.get_calendar("XNYS", start="2024-12-01", end="2025-02-01")
    if calendar.sessions_in_range("2025-01-01", "2025-01-31")[0] != FIRST_TEST_ORIGIN:
        raise ValueError("Configured first test origin differs from the exchange calendar")
    panel = build_panel(root)
    if panel.trading_date.max() >= pd.Timestamp("2025-01-01"):
        raise ValueError("Training panel contains test observations")
    features = feature_list(panel)
    base = root / "data/baselines"
    if features != json.loads((base / "features.json").read_text()):
        raise ValueError("Feature list differs from previous validation")
    ridge_choice = json.loads((base / "selection.json").read_text())
    boosted_choice = json.loads((current(root / "data/boosting") / "selection.json").read_text())
    optimized = json.loads((current(root / "data/optimization") / "manifest.json").read_text())
    models = output / "models"
    models.mkdir(parents=True)
    configurations = {}
    for ticker in sorted(panel.ticker.unique()):
        samples = sequences(panel, ticker, features, 30)
        for h in (1, 5, 20):
            frame = eligible(panel, ticker, h, features)
            target = frame[f"target_{h}"]
            for family in FAMILIES:
                key = f"{family}_{ticker}_{h}"
                started = time.perf_counter()
                meta = {
                    "model": family,
                    "ticker": ticker,
                    "horizon": h,
                    "training_rows": len(frame),
                    "features": features,
                }
                if family == "zero":
                    artifact = {"constant": 0.0, "metadata": meta}
                elif family == "mean":
                    artifact = {"constant": float(h * frame.return_0.mean()), "metadata": meta}
                elif family == "lstm":
                    first_inner = samples.rows.loc[
                        samples.rows.trading_date.dt.year == 2024, "trading_date"
                    ].min()
                    inner_train, inner_val = split(samples.rows, h, first_inner, FIRST_TEST_ORIGIN)
                    valid = samples.rows[f"target_{h}"].notna()
                    valid &= samples.rows[f"maturity_{h}"] < FIRST_TEST_ORIGIN
                    final_indices = np.flatnonzero(valid.to_numpy())
                    if samples.rows.iloc[inner_train][f"maturity_{h}"].max() >= first_inner:
                        raise ValueError("Inner label maturity crossed boundary")
                    target_values = samples.rows[f"target_{h}"].to_numpy(dtype=float)
                    scaler = fit_scaler(samples, inner_train)
                    xtrain = scale_windows(samples.windows[inner_train], scaler)
                    xval = scale_windows(samples.windows[inner_val], scaler)
                    _, _, _, epoch, history = fit_model(
                        xtrain,
                        target_values[inner_train],
                        device=device_for(),
                        epochs=30,
                        patience=5,
                        validation=(xval, target_values[inner_val]),
                    )
                    scaler = fit_scaler(samples, final_indices)
                    xfinal = scale_windows(samples.windows[final_indices], scaler)
                    net, center, scale, _, final_history = fit_model(
                        xfinal,
                        target_values[final_indices],
                        device=device_for(),
                        epochs=epoch,
                    )
                    meta.update(
                        {
                            "selected_epoch": epoch,
                            "inner_first": str(first_inner.date()),
                            "sequence_rows": len(final_indices),
                            "lookback": 30,
                            "seed": 42,
                            "inner_history": history,
                            "final_history": final_history,
                        }
                    )
                    artifact = checkpoint(net, scaler, features, 30, center, scale, meta)
                else:
                    if family == "ridge":
                        alpha = ridge_choice[f"{ticker}_{h}"]["alpha"]
                        estimator = ridge(alpha)
                        meta["alpha"] = alpha
                    elif family in ("xgboost", "lightgbm"):
                        choice = boosted_choice[f"{family}_{ticker}_{h}"]["selected"]
                        config = CONFIGS[family][choice]
                        estimator = original_estimator(family, config)
                        meta["config"] = config
                    else:
                        model_family = family.removeprefix("optimized_")
                        config = optimized["selection"][model_family]["params"]
                        estimator = tuned_estimator(model_family, config)
                        meta["config"] = config
                    estimator.fit(frame[features], target)
                    artifact = ForecastModel(estimator, features, meta)
                duration = time.perf_counter() - started
                suffix = ".pt" if family == "lstm" else ".joblib"
                path = models / (key + suffix)
                if family == "lstm":
                    torch.save(artifact, path)
                else:
                    joblib.dump(artifact, path)
                configurations[key] = {
                    "file": path.name,
                    "training_seconds": duration,
                    "training_rows": len(frame),
                    "parameters": {
                        k: v
                        for k, v in meta.items()
                        if k not in ("features", "inner_history", "final_history")
                    },
                }
                print("Trained", key, flush=True)
    (output / "training.json").write_text(json.dumps(configurations, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    train()
