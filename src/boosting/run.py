"""Fit and evaluate boosted trees on the established validation folds."""

import json
import logging
import os
import tempfile
import time
import uuid
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd

from marketdata.archive import atomic_write
from marketdata.sample import ROOT
from src.baselines.dataset import build_panel
from src.baselines.models import feature_list, metrics, split_fold
from src.boosting.models import CONFIGS, ForecastModel, estimator, select_config

SNAPSHOT = "c89c9f263ca40094ad2db583c125720018ffdcd7a8f71f2dfc4f5321ae870eed"


def assert_alignment(validation, reference, ticker, horizon, year):
    reference = reference[
        (reference.ticker == ticker)
        & (reference.horizon == horizon)
        & (reference.model == "zero")
        & (reference.trading_date.dt.year == year)
    ].sort_values("trading_date")
    candidate = validation.sort_values("trading_date")
    if len(reference) != len(candidate):
        raise ValueError("Phase 5 origin count differs")
    if not np.array_equal(reference.trading_date.to_numpy(), candidate.trading_date.to_numpy()):
        raise ValueError("Phase 5 forecast origins differ")
    if not np.array_equal(
        reference.maturity.to_numpy(), candidate[f"maturity_{horizon}"].to_numpy()
    ):
        raise ValueError("Phase 5 target maturity dates differ")
    np.testing.assert_allclose(reference.actual_return, candidate[f"target_{horizon}"], rtol=1e-12)
    np.testing.assert_allclose(reference.origin_price, candidate.close, rtol=1e-12)
    return metrics(reference)["return_mae"]


def run(root: Path = ROOT) -> pd.DataFrame:
    root = Path(root)
    panel = build_panel(root)
    if panel.trading_date.max() >= pd.Timestamp("2025-01-01"):
        raise ValueError("Holdout observations entered the panel")
    features = feature_list(panel)
    base = root / "data/baselines"
    reference = pd.read_parquet(base / "validation_forecasts.parquet")
    reference_features = json.loads((base / "features.json").read_text())
    if features != reference_features:
        raise ValueError("Phase 5 predictor list differs")
    if reference.maturity.max() >= pd.Timestamp("2025-01-01"):
        raise ValueError("Baseline contains held-out targets")
    output_root = root / "data/boosting"
    run_id = uuid.uuid4().hex
    directory = output_root / "runs" / run_id
    model_dir = directory / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = base / "mlflow-artifacts"
    mlflow.set_tracking_uri("sqlite:///" + (base / "tracking.db").as_posix())
    name = "boosting-validation"
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=artifact_dir.as_uri())
    mlflow.set_experiment(name)
    rows, predictions, selection = [], [], {}
    for family in CONFIGS:
        for ticker in sorted(panel.ticker.unique()):
            for horizon in (1, 5, 20):
                selected, losses = select_config(panel, ticker, horizon, features, family)
                config = CONFIGS[family][selected]
                selection[f"{family}_{ticker}_{horizon}"] = {
                    "selected": selected,
                    "config": config,
                    "inner_fold_mae": losses,
                }
                for year in (2022, 2023, 2024):
                    train, valid = split_fold(panel, ticker, horizon, year, features)
                    naive_mae = assert_alignment(valid, reference, ticker, horizon, year)
                    if naive_mae == 0:
                        raise ValueError("Relative improvement undefined for zero baseline MAE")
                    start = time.perf_counter()
                    model = estimator(family, config)
                    model.fit(train[features], train[f"target_{horizon}"])
                    fit_seconds = time.perf_counter() - start
                    metadata = {
                        "family": family,
                        "ticker": ticker,
                        "horizon": horizon,
                        "year": year,
                        "snapshot": SNAPSHOT,
                        "config": config,
                        "seed": 42,
                    }
                    fitted = ForecastModel(model, features, metadata)
                    train_estimate = fitted.predict(train[features])
                    train_mae = float(np.abs(train[f"target_{horizon}"] - train_estimate).mean())
                    start = time.perf_counter()
                    estimate = fitted.predict(valid[features])
                    inference_seconds = time.perf_counter() - start
                    actual = valid[f"target_{horizon}"].to_numpy()
                    price = valid.close.to_numpy()
                    records = valid[["ticker", "trading_date", f"maturity_{horizon}"]].copy()
                    records = records.rename(columns={f"maturity_{horizon}": "maturity"})
                    records["horizon"] = horizon
                    records["model"] = family
                    records["actual_return"] = actual
                    records["predicted_return"] = estimate
                    records["origin_price"] = price
                    records["actual_price"] = price * np.exp(actual)
                    records["predicted_price"] = price * np.exp(estimate)
                    records["volatility_20"] = valid["volatility_20"].to_numpy()
                    evaluation = metrics(records)
                    improvement = 1 - evaluation["return_mae"] / naive_mae
                    path = model_dir / f"{family}_{ticker}_{horizon}_{year}.joblib"
                    with tempfile.NamedTemporaryFile(dir=model_dir, delete=False) as temporary:
                        temp_path = Path(temporary.name)
                    try:
                        joblib.dump(fitted, temp_path)
                        loaded = joblib.load(temp_path)
                        np.testing.assert_allclose(
                            loaded.predict(valid[features]), estimate, rtol=1e-12, atol=1e-12
                        )
                        os.replace(temp_path, path)
                    finally:
                        temp_path.unlink(missing_ok=True)
                    run_metrics = evaluation | {
                        "relative_mae_improvement": improvement,
                        "training_mae": train_mae,
                        "training_seconds": fit_seconds,
                        "batch_inference_seconds": inference_seconds,
                    }
                    with mlflow.start_run(run_name=f"{family}-{ticker}-{horizon}-{year}"):
                        mlflow.log_params(
                            metadata
                            | {
                                "features": json.dumps(features),
                                "training_rows": len(train),
                            }
                        )
                        mlflow.log_metrics(run_metrics)
                        mlflow.log_artifact(str(path))
                    rows.append(
                        {
                            "ticker": ticker,
                            "horizon": horizon,
                            "year": year,
                            "model": family,
                            **run_metrics,
                            "config": selected,
                        }
                    )
                    predictions.append(records)
                    logging.info(
                        "Validated %s %s horizon %s year %s", family, ticker, horizon, year
                    )
    result = pd.DataFrame(rows)
    result.to_parquet(directory / "validation_metrics.parquet", index=False)
    pd.concat(predictions, ignore_index=True).to_parquet(
        directory / "validation_forecasts.parquet", index=False
    )
    (directory / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    atomic_write(output_root / "latest.txt", run_id.encode())
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run()
