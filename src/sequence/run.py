"""Train direct LSTMs with inner temporal stopping and annual outer folds."""

import json
import logging
import time
import uuid
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch

from marketdata.archive import atomic_write
from marketdata.sample import ROOT
from src.baselines.dataset import build_panel
from src.baselines.models import feature_list, metrics
from src.sequence.data import fit_scaler, scale_windows, sequences, split
from src.sequence.model import checkpoint, device_for, fit_model, predict

LOOKBACK = 30
SNAPSHOT = "c89c9f263ca40094ad2db583c125720018ffdcd7a8f71f2dfc4f5321ae870eed"


def align_reference(validation, baseline, ticker, horizon, year):
    reference = baseline[
        (baseline.ticker == ticker)
        & (baseline.horizon == horizon)
        & (baseline.model == "zero")
        & (baseline.trading_date.dt.year == year)
    ].copy()
    check = validation.merge(
        reference,
        on=["ticker", "trading_date"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_baseline"),
        indicator=True,
    )
    if not check["_merge"].eq("both").all():
        raise ValueError("Sequence origin missing from baseline comparison")
    if not np.array_equal(check[f"maturity_{horizon}"].to_numpy(), check.maturity.to_numpy()):
        raise ValueError("Sequence maturity differs from baseline")
    np.testing.assert_allclose(check[f"target_{horizon}"], check.actual_return, rtol=1e-12)
    np.testing.assert_allclose(check.close, check.origin_price, rtol=1e-12)
    if not len(reference):
        raise ValueError("Empty baseline comparison")
    return len(reference), check


def run(root: Path = ROOT):
    root = Path(root)
    panel = build_panel(root)
    if panel.trading_date.max() >= pd.Timestamp("2025-01-01"):
        raise ValueError("Holdout entered the sequence panel")
    features = feature_list(panel)
    base = root / "data/baselines"
    baseline = pd.read_parquet(base / "validation_forecasts.parquet")
    if features != json.loads((base / "features.json").read_text()):
        raise ValueError("Feature order differs from baseline")
    device = device_for()
    output_root = root / "data/sequence"
    run_id = uuid.uuid4().hex
    directory = output_root / "runs" / run_id
    models = directory / "models"
    models.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + (base / "tracking.db").as_posix())
    name = "lstm-validation"
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(base / "mlflow-artifacts").as_uri())
    mlflow.set_experiment(name)
    all_forecasts, summaries, histories = [], [], {}
    for ticker in sorted(panel.ticker.unique()):
        samples = sequences(panel, ticker, features, LOOKBACK)
        for horizon in (1, 5, 20):
            for year in (2022, 2023, 2024):
                dates = samples.rows.trading_date
                outer_first = dates[dates.dt.year == year].min()
                inner_first = dates[dates.dt.year == year - 1].min()
                outer_train, outer_val = split(
                    samples.rows, horizon, outer_first, pd.Timestamp(year + 1, 1, 1)
                )
                inner_train, inner_val = split(samples.rows, horizon, inner_first, outer_first)
                if samples.rows.iloc[inner_val][f"maturity_{horizon}"].max() >= outer_first:
                    raise ValueError("Inner stopping outcome crosses the outer boundary")
                target = samples.rows[f"target_{horizon}"].to_numpy(dtype=float)
                inner_scaler = fit_scaler(samples, inner_train)
                x_inner = scale_windows(samples.windows[inner_train], inner_scaler)
                x_stop = scale_windows(samples.windows[inner_val], inner_scaler)
                start = time.perf_counter()
                _, _, _, epoch, curve = fit_model(
                    x_inner,
                    target[inner_train],
                    device=device,
                    validation=(x_stop, target[inner_val]),
                    epochs=30,
                    patience=5,
                )
                scaler = fit_scaler(samples, outer_train)
                x_train = scale_windows(samples.windows[outer_train], scaler)
                model, center, scale, _, final_curve = fit_model(
                    x_train,
                    target[outer_train],
                    device=device,
                    epochs=epoch,
                )
                train_seconds = time.perf_counter() - start
                validation = samples.rows.iloc[outer_val].copy()
                baseline_count, check = align_reference(validation, baseline, ticker, horizon, year)
                metadata = {
                    "ticker": ticker,
                    "horizon": horizon,
                    "year": year,
                    "snapshot": SNAPSHOT,
                    "inner_first": str(inner_first.date()),
                    "outer_first": str(outer_first.date()),
                    "selected_epoch": epoch,
                    "device": str(device),
                    "seed": 42,
                }
                saved = checkpoint(model, scaler, features, LOOKBACK, center, scale, metadata)
                path = models / f"lstm_{ticker}_{horizon}_{year}.pt"
                torch.save(saved, path)
                loaded = torch.load(path, map_location="cpu", weights_only=True)
                start = time.perf_counter()
                estimate = predict(loaded, samples.windows[outer_val], features, device=device)
                inference_seconds = time.perf_counter() - start
                with torch.no_grad():
                    model.eval()
                    scaled = scale_windows(samples.windows[outer_val], scaler)
                    direct = (
                        model(torch.as_tensor(scaled, device=device)).cpu().numpy() * scale + center
                    )
                np.testing.assert_allclose(estimate, direct, rtol=1e-6, atol=1e-7)
                cpu_estimate = predict(
                    loaded, samples.windows[outer_val], features, device=torch.device("cpu")
                )
                np.testing.assert_allclose(estimate, cpu_estimate, rtol=1e-4, atol=1e-6)
                fitted_train = predict(
                    loaded, samples.windows[outer_train], features, device=device
                )
                train_mae = float(np.mean(np.abs(fitted_train - target[outer_train])))
                records = validation[["ticker", "trading_date", f"maturity_{horizon}"]].copy()
                records = records.rename(columns={f"maturity_{horizon}": "maturity"})
                records["horizon"] = horizon
                records["model"] = "lstm"
                records["actual_return"] = target[outer_val]
                records["predicted_return"] = estimate
                records["origin_price"] = validation.close.to_numpy()
                records["actual_price"] = records.origin_price * np.exp(records.actual_return)
                records["predicted_price"] = records.origin_price * np.exp(records.predicted_return)
                records["volatility_20"] = validation.volatility_20.to_numpy()
                evaluation = metrics(records)
                naive_mae = float(np.abs(check.actual_return).mean())
                if naive_mae == 0:
                    raise ValueError("Zero benchmark MAE")
                values = evaluation | {
                    "relative_mae_improvement": 1 - evaluation["return_mae"] / naive_mae,
                    "training_mae": train_mae,
                    "training_seconds": train_seconds,
                    "batch_inference_seconds": inference_seconds,
                    "selected_epoch": epoch,
                    "baseline_origins": baseline_count,
                    "sequence_origins": len(validation),
                }
                key = f"{ticker}_{horizon}_{year}"
                history_path = directory / f"curve_{key}.json"
                history_path.write_text(
                    json.dumps({"inner": curve, "final": final_curve}), encoding="utf-8"
                )
                histories[key] = {"inner": curve, "final": final_curve}
                with mlflow.start_run(run_name=f"lstm-{key}"):
                    mlflow.log_params(
                        metadata
                        | {
                            "features": json.dumps(features),
                            "lookback": LOOKBACK,
                            "hidden": 32,
                            "dropout": 0.1,
                            "learning_rate": 0.001,
                            "batch_size": 64,
                            "weight_decay": 1e-4,
                            "clip": 1.0,
                            "patience": 5,
                            "max_epochs": 30,
                            "inner_training_rows": len(inner_train),
                            "inner_validation_rows": len(inner_val),
                            "outer_training_rows": len(outer_train),
                        }
                    )
                    mlflow.log_metrics(values)
                    mlflow.log_artifact(str(path))
                    mlflow.log_artifact(str(history_path))
                summaries.append(
                    {"ticker": ticker, "horizon": horizon, "year": year, "model": "lstm", **values}
                )
                all_forecasts.append(records)
                logging.info("LSTM %s h%s %s epoch %s", ticker, horizon, year, epoch)
    pd.concat(all_forecasts, ignore_index=True).to_parquet(
        directory / "validation_forecasts.parquet", index=False
    )
    pd.DataFrame(summaries).to_parquet(directory / "validation_metrics.parquet", index=False)
    (directory / "histories.json").write_text(json.dumps(histories), encoding="utf-8")
    atomic_write(output_root / "latest.txt", run_id.encode())
    return directory


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(run())
