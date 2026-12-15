"""Run bounded inner studies and evaluate their frozen selections on outer folds."""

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
import optuna
import pandas as pd

from marketdata.archive import atomic_write, digest
from marketdata.sample import ROOT
from src.baselines.dataset import build_panel
from src.baselines.models import feature_list, metrics, split_fold
from src.boosting.models import ForecastModel
from src.boosting.run import SNAPSHOT, assert_alignment
from src.optimization.search import (
    BASE_PARAMS,
    N_TRIALS,
    SEARCH_SPACE,
    SEED,
    create_study,
    estimator,
    inner_folds,
    objective,
)

LOG = logging.getLogger(__name__)


def run(root: Path = ROOT):
    root = Path(root)
    panel = build_panel(root)
    if panel.trading_date.max() >= pd.Timestamp("2025-01-01"):
        raise ValueError("Held-out data entered optimization panel")
    features = feature_list(panel)
    baseline_root = root / "data/baselines"
    reference = pd.read_parquet(baseline_root / "validation_forecasts.parquet")
    if features != json.loads((baseline_root / "features.json").read_text()):
        raise ValueError("Feature order differs from the baseline")
    study_boundary = pd.Timestamp("2022-01-01")
    study_panel = panel[panel.trading_date < study_boundary].copy()
    for horizon in (1, 5, 20):
        study_panel.loc[
            study_panel[f"maturity_{horizon}"] >= study_boundary, f"target_{horizon}"
        ] = np.nan
    folds = inner_folds(study_panel, features)
    if len(folds) != 18:
        raise ValueError("Expected two stocks, three horizons, and three inner years")
    root_output = root / "data/optimization"
    run_id = uuid.uuid4().hex
    output = root_output / "runs" / run_id
    model_dir = output / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    feature_hash = digest(root / "configs/features.toml")
    ordered_features_hash = digest(baseline_root / "features.json")
    artifact_dir = baseline_root / "mlflow-artifacts"
    mlflow.set_tracking_uri("sqlite:///" + (baseline_root / "tracking.db").as_posix())
    name = "optuna-boosting-validation"
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=artifact_dir.as_uri())
    mlflow.set_experiment(name)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    metrics_rows, forecast_rows, selected = [], [], {}
    for family in ("xgboost", "lightgbm"):
        storage = "sqlite:///" + (output / "studies.db").as_posix()
        study = create_study(family, storage, f"{family}-{run_id}")

        def log_trial(study_obj, trial, family=family):
            with mlflow.start_run(run_name=f"optuna-{family}-{run_id}-{trial.number}"):
                mlflow.log_params(
                    {
                        "kind": "trial",
                        "family": family,
                        "study": study_obj.study_name,
                        "trial": trial.number,
                        "status": trial.state.name,
                        "seed": SEED,
                        "snapshot": SNAPSHOT,
                        "feature_config_sha256": feature_hash,
                        "features_sha256": ordered_features_hash,
                        **trial.params,
                    }
                )
                if trial.value is not None:
                    mlflow.log_metric("inner_mean_mae", trial.value)
                if "duration_seconds" in trial.user_attrs:
                    mlflow.log_metric("duration_seconds", trial.user_attrs["duration_seconds"])
                    mlflow.log_dict(trial.user_attrs["cells"], "inner_fold_metrics.json")
            LOG.info("%s trial %s %s", family, trial.number, trial.state.name)

        study.optimize(
            lambda trial, family=family: objective(trial, family, folds, features),
            n_trials=N_TRIALS,
            n_jobs=1,
            callbacks=[log_trial],
        )
        if len(study.trials) != N_TRIALS or any(t.state.name != "COMPLETE" for t in study.trials):
            raise ValueError("Study did not complete the configured trial budget")
        best = study.best_trial
        selected[family] = {
            "best_trial": best.number,
            "params": best.params,
            "inner_mae": best.value,
            "reference_trial_mae": study.trials[0].value,
            "trials": [
                {
                    "number": t.number,
                    "params": t.params,
                    "value": t.value,
                    "status": t.state.name,
                    "duration_seconds": t.user_attrs["duration_seconds"],
                }
                for t in study.trials
            ],
        }
        for ticker in sorted(panel.ticker.unique()):
            for horizon in (1, 5, 20):
                for year in (2022, 2023, 2024):
                    train, valid = split_fold(panel, ticker, horizon, year, features)
                    naive_mae = assert_alignment(valid, reference, ticker, horizon, year)
                    if naive_mae <= 0:
                        raise ValueError("Relative improvement is undefined")
                    started = time.perf_counter()
                    model = estimator(family, best.params)
                    model.fit(train[features], train[f"target_{horizon}"])
                    train_time = time.perf_counter() - started
                    metadata = {
                        "family": f"optimized_{family}",
                        "ticker": ticker,
                        "horizon": horizon,
                        "year": year,
                        "snapshot": SNAPSHOT,
                        "params": best.params,
                        "seed": SEED,
                        "feature_config_sha256": feature_hash,
                        "features_sha256": ordered_features_hash,
                        "study": study.study_name,
                    }
                    fitted = ForecastModel(model, features, metadata)
                    train_mae = float(
                        np.abs(train[f"target_{horizon}"] - fitted.predict(train[features])).mean()
                    )
                    started = time.perf_counter()
                    estimate = fitted.predict(valid[features])
                    inference_time = time.perf_counter() - started
                    actual = valid[f"target_{horizon}"].to_numpy()
                    price = valid.close.to_numpy()
                    records = valid[["ticker", "trading_date", f"maturity_{horizon}"]].copy()
                    records = records.rename(columns={f"maturity_{horizon}": "maturity"})
                    records["horizon"] = horizon
                    records["model"] = f"optimized_{family}"
                    records["actual_return"] = actual
                    records["predicted_return"] = estimate
                    records["origin_price"] = price
                    records["actual_price"] = price * np.exp(actual)
                    records["predicted_price"] = price * np.exp(estimate)
                    records["volatility_20"] = valid.volatility_20.to_numpy()
                    evaluation = metrics(records)
                    values = evaluation | {
                        "relative_mae_improvement": 1 - evaluation["return_mae"] / naive_mae,
                        "training_mae": train_mae,
                        "training_seconds": train_time,
                        "batch_inference_seconds": inference_time,
                    }
                    path = model_dir / f"{family}_{ticker}_{horizon}_{year}.joblib"
                    with tempfile.NamedTemporaryFile(dir=model_dir, delete=False) as temp:
                        temporary = Path(temp.name)
                    try:
                        joblib.dump(fitted, temporary)
                        loaded = joblib.load(temporary)
                        np.testing.assert_allclose(
                            loaded.predict(valid[features]),
                            estimate,
                            rtol=1e-12,
                            atol=1e-12,
                        )
                        os.replace(temporary, path)
                    finally:
                        temporary.unlink(missing_ok=True)
                    with mlflow.start_run(run_name=f"optimized-{family}-{ticker}-{horizon}-{year}"):
                        mlflow.log_params(
                            metadata
                            | {
                                "kind": "outer",
                                "features": json.dumps(features),
                                "training_rows": len(train),
                                "best_trial": best.number,
                            }
                        )
                        mlflow.log_metrics(values)
                        mlflow.log_artifact(str(path))
                    metrics_rows.append(
                        {
                            "ticker": ticker,
                            "horizon": horizon,
                            "year": year,
                            "model": f"optimized_{family}",
                            **values,
                        }
                    )
                    forecast_rows.append(records)
                    LOG.info("Outer %s %s h%s %s", family, ticker, horizon, year)
    pd.DataFrame(metrics_rows).to_parquet(output / "validation_metrics.parquet", index=False)
    pd.concat(forecast_rows, ignore_index=True).to_parquet(
        output / "validation_forecasts.parquet", index=False
    )
    manifest = {
        "snapshot": SNAPSHOT,
        "feature_config_sha256": feature_hash,
        "features_sha256": ordered_features_hash,
        "seed": SEED,
        "trials_per_family": N_TRIALS,
        "inner_years": [2019, 2020, 2021],
        "objective": "equal-cell mean return MAE",
        "reference_candidates": BASE_PARAMS,
        "search_space": SEARCH_SPACE,
        "selection": selected,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    atomic_write(root_output / "latest.txt", run_id.encode())
    return output


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(run())
