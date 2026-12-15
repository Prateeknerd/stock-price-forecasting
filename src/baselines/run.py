"""Run the frozen 2022–2024 validation study and track local experiments."""

import json
import logging
import tempfile
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd

from marketdata.sample import ROOT
from src.baselines.dataset import build_panel
from src.baselines.models import choose_alpha, feature_list, metrics, predictions, split_fold


def run(root: Path = ROOT):
    root = Path(root)
    panel = build_panel(root)
    features = feature_list(panel)
    if panel.trading_date.max() >= pd.Timestamp("2025-01-01"):
        raise ValueError("Holdout observations entered the panel")
    directory = root / "data/baselines"
    directory.mkdir(parents=True, exist_ok=True)
    artifact_dir = directory / "mlflow-artifacts"
    artifact_dir.mkdir(exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + (directory / "tracking.db").as_posix())
    experiment_name = "baseline-validation"
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        mlflow.create_experiment(experiment_name, artifact_location=artifact_dir.as_uri())
    mlflow.set_experiment(experiment_name)
    records, rows, selected = [], [], {}
    snapshot = "c89c9f263ca40094ad2db583c125720018ffdcd7a8f71f2dfc4f5321ae870eed"
    for ticker in sorted(panel.ticker.unique()):
        for horizon in (1, 5, 20):
            alpha, search = choose_alpha(panel, ticker, horizon, features)
            selected[f"{ticker}_{horizon}"] = {
                "alpha": alpha,
                "inner_fold_mae": {str(k): v for k, v in search.items()},
            }
            for year in (2022, 2023, 2024):
                train, validation = split_fold(panel, ticker, horizon, year, features)
                forecasts = predictions(train, validation, horizon, features, alpha)
                naive_mae = metrics(forecasts["zero"][0])["return_mae"]
                if naive_mae == 0:
                    raise ValueError("Relative improvement is undefined for zero naive error")
                for model_name, (
                    prediction,
                    model,
                    fit_seconds,
                    inference_seconds,
                ) in forecasts.items():
                    evaluation = metrics(prediction)
                    improvement = 1 - evaluation["return_mae"] / naive_mae
                    with mlflow.start_run(run_name=f"{ticker}-{horizon}-{year}-{model_name}"):
                        mlflow.log_params(
                            {
                                "ticker": ticker,
                                "horizon": horizon,
                                "year": year,
                                "model": model_name,
                                "snapshot": snapshot,
                                "training_rows": len(train),
                                "alpha": alpha,
                                "features": json.dumps(features),
                            }
                        )
                        mlflow.log_metrics(
                            evaluation
                            | {
                                "relative_mae_improvement": improvement,
                                "training_seconds": fit_seconds,
                                "batch_inference_seconds": inference_seconds,
                            }
                        )
                        if model is not None:
                            with tempfile.TemporaryDirectory() as tmp:
                                file = Path(tmp) / "model.joblib"
                                joblib.dump(model, file)
                                loaded = joblib.load(file)
                                if not np.allclose(
                                    loaded.predict(validation[features]),
                                    model.predict(validation[features]),
                                ):
                                    raise ValueError("Reloaded model predictions differ")
                                mlflow.log_artifact(str(file))
                    records.append(prediction)
                    rows.append(
                        {
                            "ticker": ticker,
                            "horizon": horizon,
                            "year": year,
                            "model": model_name,
                            "alpha": alpha,
                            **evaluation,
                            "relative_mae_improvement": improvement,
                            "training_seconds": fit_seconds,
                            "batch_inference_seconds": inference_seconds,
                        }
                    )
                logging.info("Validated %s horizon %s year %s", ticker, horizon, year)
    forecasts = pd.concat(records, ignore_index=True)
    forecasts.to_parquet(directory / "validation_forecasts.parquet", index=False)
    pd.DataFrame(rows).to_parquet(directory / "validation_metrics.parquet", index=False)
    (directory / "selection.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    (directory / "features.json").write_text(json.dumps(features, indent=2), encoding="utf-8")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run()
