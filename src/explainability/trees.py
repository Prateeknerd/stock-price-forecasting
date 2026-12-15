"""Explain frozen optimized tree forecasts on fixed pre-2025 samples."""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from marketdata.archive import digest
from marketdata.sample import ROOT
from src.baselines.dataset import build_panel
from src.baselines.models import feature_list
from src.uncertainty.integrity import verify


def explain(model, frame: pd.DataFrame):
    """Tree-path SHAP in raw cumulative-log-return units."""
    if list(frame.columns) != model.features:
        raise ValueError("Feature ordering differs from the frozen model")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Explanation features must be finite")
    tree = shap.TreeExplainer(
        model.model, feature_perturbation="tree_path_dependent", model_output="raw"
    )
    values = np.asarray(tree.shap_values(frame))
    base = float(np.asarray(tree.expected_value).reshape(-1)[0])
    predictions = model.predict(frame)
    if values.shape != (len(frame), len(frame.columns)):
        raise ValueError("Unexpected SHAP shape")
    error = np.abs(values.sum(axis=1) + base - predictions)
    if not np.isfinite(values).all() or error.max(initial=0) > 1e-6:
        raise ValueError("SHAP additivity check failed")
    return values, base, predictions, error


def generate(root: Path = ROOT):
    root = Path(root)
    frozen = verify(root)
    panel = build_panel(root)
    if panel.trading_date.max() >= pd.Timestamp("2025-01-01"):
        raise ValueError("Explanation sample contains test observations")
    features = feature_list(panel)
    out = root / "data/explainability"
    out.mkdir(parents=True, exist_ok=True)
    observations, contributions, model_info = [], [], []
    for family in ("optimized_xgboost", "optimized_lightgbm"):
        for ticker in ("AAPL", "MSFT"):
            eligible = panel[(panel.ticker == ticker) & (panel.trading_date.dt.year >= 2022)]
            eligible = eligible[eligible[features].notna().all(axis=1)]
            samples = []
            for year in (2022, 2023, 2024):
                year_rows = eligible[eligible.trading_date.dt.year == year].sort_values(
                    "trading_date"
                )
                if len(year_rows) < 40:
                    raise ValueError("Insufficient pre-2025 explanation observations")
                samples.append(year_rows.iloc[np.linspace(0, len(year_rows) - 1, 40, dtype=int)])
            sample = pd.concat(samples).sort_values("trading_date").reset_index(drop=True)
            for horizon in (1, 5, 20):
                key = f"{family}_{ticker}_{horizon}"
                path = root / "data/final/models" / frozen["models"][key]["file"]
                if digest(path) != frozen["artifacts_sha256"][key]:
                    raise ValueError("Model artifact hash mismatch")
                model = joblib.load(path)
                if model.metadata["ticker"] != ticker or model.metadata["horizon"] != horizon:
                    raise ValueError("Model metadata mismatch")
                started = time.perf_counter()
                values, base, predictions, errors = explain(model, sample[features])
                elapsed = time.perf_counter() - started
                for i, row in sample.iterrows():
                    date = row.trading_date
                    observations.append(
                        {
                            "model": family,
                            "ticker": ticker,
                            "horizon": horizon,
                            "trading_date": date,
                            "base": base,
                            "prediction": float(predictions[i]),
                            "additivity_error": float(errors[i]),
                        }
                    )
                    for j, feature in enumerate(features):
                        contributions.append(
                            {
                                "model": family,
                                "ticker": ticker,
                                "horizon": horizon,
                                "trading_date": date,
                                "feature": feature,
                                "feature_value": float(row[feature]),
                                "shap_value": float(values[i, j]),
                            }
                        )
                model_info.append(
                    {
                        "model": family,
                        "ticker": ticker,
                        "horizon": horizon,
                        "model_sha256": digest(path),
                        "n": len(sample),
                        "duration_seconds": elapsed,
                        "max_additivity_error": float(errors.max()),
                    }
                )
    obs = pd.DataFrame(observations)
    long = pd.DataFrame(contributions)
    obs.to_parquet(out / "observations.parquet", index=False)
    long.to_parquet(out / "contributions.parquet", index=False)
    training = panel[panel.trading_date < pd.Timestamp("2022-01-01")]
    correlation = []
    for ticker, group in training.groupby("ticker"):
        matrix = group[features].corr()
        for i, left in enumerate(features):
            for right in features[i + 1 :]:
                value = matrix.loc[left, right]
                if pd.notna(value) and abs(value) >= 0.9:
                    correlation.append(
                        {
                            "ticker": ticker,
                            "left": left,
                            "right": right,
                            "correlation": float(value),
                        }
                    )
    (out / "metadata.json").write_text(
        json.dumps(
            {
                "method": "TreeExplainer tree_path_dependent raw",
                "sample": "40 evenly spaced complete origin rows per year from 2022-2024 per stock",
                "background": "training path counts encoded in each frozen tree model",
                "model_period_caveat": (
                    "final models were fitted through 2024; explanations are in-sample"
                ),
                "features": features,
                "models": model_info,
                "training_correlations_abs_ge_0_9": correlation,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out


if __name__ == "__main__":
    print(generate())
