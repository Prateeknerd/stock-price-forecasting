"""Execute the pre-frozen holdout once, using only already-fitted models."""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from marketdata.archive import atomic_write, digest
from marketdata.sample import ROOT
from src.baselines.dataset import build_panel
from src.baselines.models import feature_list, metrics
from src.final.data import test_panel
from src.final.forecast import records_for
from src.final.freeze import verify
from src.final.tracking import track
from src.final.training import FAMILIES, FIRST_TEST_ORIGIN
from src.sequence.data import sequences
from src.sequence.model import device_for, predict


def evaluate(root: Path = ROOT):
    root = Path(root)
    final = root / "data/final"
    manifest = verify(root)
    marker = final / "test_started"
    with marker.open("x", encoding="utf-8") as stream:
        stream.write(digest(final / "manifest.json"))
    panel = test_panel(root)
    prior = build_panel(root)
    features = feature_list(prior)
    original = prior.sort_values(["ticker", "trading_date"]).reset_index(drop=True)
    rebuilt = (
        panel[panel.trading_date < "2025-01-01"]
        .sort_values(["ticker", "trading_date"])
        .reset_index(drop=True)
    )
    if not original[["ticker", "trading_date"]].equals(rebuilt[["ticker", "trading_date"]]):
        raise ValueError("Historical features changed")
    np.testing.assert_allclose(original[features], rebuilt[features], rtol=1e-12, equal_nan=True)
    collected, summary = [], []
    device = device_for()
    for ticker in ("AAPL", "MSFT"):
        seq = sequences(panel, ticker, features, 30)
        for horizon in (1, 5, 20):
            eligible = seq.rows.trading_date >= FIRST_TEST_ORIGIN
            eligible &= seq.rows.trading_date < pd.Timestamp("2026-01-01")
            eligible &= seq.rows[f"target_{horizon}"].notna()
            eligible &= seq.rows[f"maturity_{horizon}"] < pd.Timestamp("2026-01-01")
            indices = np.flatnonzero(eligible.to_numpy())
            valid = seq.rows.iloc[indices].copy()
            if valid.empty:
                raise ValueError("No eligible test origins")
            data = valid[features]
            target = valid[f"target_{horizon}"].to_numpy()
            benchmark = float(np.abs(target).mean())
            if benchmark == 0:
                raise ValueError("Zero baseline MAE")
            for family in FAMILIES:
                key = f"{family}_{ticker}_{horizon}"
                config = manifest["models"][key]
                path = final / "models" / config["file"]
                if family == "lstm":
                    model = torch.load(path, map_location="cpu", weights_only=True)
                    started = time.perf_counter()
                    estimate = predict(model, seq.windows[indices], features, device=device)
                    inference_seconds = time.perf_counter() - started
                    cpu = predict(model, seq.windows[indices], features, device=torch.device("cpu"))
                    np.testing.assert_allclose(estimate, cpu, rtol=1e-4, atol=1e-6)
                else:
                    model = joblib.load(path)
                    started = time.perf_counter()
                    if family in ("zero", "mean"):
                        estimate = np.full(len(valid), model["constant"])
                    else:
                        estimate = model.predict(data)
                    inference_seconds = time.perf_counter() - started
                records = records_for(
                    valid, estimate, horizon, family, manifest["artifacts_sha256"][key]
                )
                evaluation = metrics(records)
                summary.append(
                    {
                        "ticker": ticker,
                        "horizon": horizon,
                        "model": family,
                        **evaluation,
                        "relative_mae_improvement": 1 - evaluation["return_mae"] / benchmark,
                        "training_seconds": config["training_seconds"],
                        "batch_inference_seconds": inference_seconds,
                    }
                )
                collected.append(records)
    forecasts = pd.concat(collected, ignore_index=True)
    scores = pd.DataFrame(summary)
    forecasts.to_parquet(final / "test_forecasts.parquet", index=False)
    scores.to_parquet(final / "test_metrics.parquet", index=False)
    ready = {
        name: digest(final / name) for name in ("test_forecasts.parquet", "test_metrics.parquet")
    }
    atomic_write(final / "forecast_ready", json.dumps(ready).encode())
    track(root)
    return forecasts, scores


if __name__ == "__main__":
    result, _ = evaluate()
    print("Recorded", len(result), "holdout forecasts.")
